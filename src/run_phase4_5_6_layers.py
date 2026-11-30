"""Unified Phase 3b, 4, 5, 6 Ablation & Stacked Progression Runner.

Flags:
  --phase3b   Refine Two-Engine RRF + Simulators + MetFrag tie-breaker -> phase3_best_lists.pkl
  --phase4    Ablate ExtLib, D-L1, FR 3-25, P5 pilot
  --phase5    Ablate APRIOR, NPX, E180X 1.1, UNIQ 1.1, Formula Guard pilot
  --phase6    Ablate 4-model Cross-Modal Neural Scorers & VT0 + VTLP pilot/full
  --stack     Run final cumulative stacked progression & print complete comparison table
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.chemical_priors import (
    apply_e180x_demotion,
    apply_element_formula_guard,
    apply_prior_rerank,
    apply_uniq_11,
    build_e180x_synthetic_keys,
    featurize_smiles_batch,
    score_aprior_candidates,
    train_aprior_models,
    train_npx_model,
)
from src.engine2 import load_e2_modules
from src.eval_v2_suite import (
    compute_lb_proxy,
    load_v2_asset_paths,
    score_ranked_lists,
    setup_v4b_imports,
)
from src.fusion import apply_rank2_insert, rerank_with_simulators, rrf_fuse_lists
from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.neural_scorers import (
    VT0Overlay,
    apply_vt0_overlay,
    combine_neural_scorer_dicts,
    score_candidates_with_all_scorers,
)
from src.post_layers import (
    ExtLibOverlay,
    apply_dl1_to_split,
    apply_extlib_overlay,
    apply_fr325_to_items,
    build_dl1_library_from_spec_cache,
    load_fr325,
    precompute_dl1_panel_inputs,
    run_p5_pilot_on_c3_and_ext,
    score_fr325_lists,
    _load_py,
)
from src.pubchem_channel import MergeConfig, PriorConfig
from src.run_phase3_engine1_fixes import _update_gpu_telemetry, build_e1_merged_lists
from src.run_phase3_engine2_fusion import _e2_ranked_items


def eval_splits_full(queries: Sequence[dict], lists_by_split: Dict[str, Dict[int, List[dict]]]) -> dict:
    """Comprehensive leak-free evaluation across all splits + ext sub-regimes & sources."""
    metrics: dict = {}
    for sname, qmap in lists_by_split.items():
        qis = sorted(qmap.keys())
        ranked = [[it["key"] for it in qmap[qi]] for qi in qis]
        truths = [queries[qi]["key"] for qi in qis]
        metrics[sname] = score_ranked_lists(ranked, truths)

    if "ext_unseen_large" in lists_by_split:
        qmap = lists_by_split["ext_unseen_large"]
        for sub_key, cond_fn in [
            ("ext_unseen_np_69", lambda q: q.get("subsplit") == "ext_unseen_np"),
            ("massbank_unseen", lambda q: q.get("subsplit") == "massbank_unseen"),
            ("fraghub_unseen", lambda q: q.get("subsplit") == "fraghub_unseen"),
            ("ext_c2", lambda q: q.get("ext_regime") == "ext_c2"),
            ("ext_c3", lambda q: q.get("ext_regime") == "ext_c3"),
            ("ext_c4", lambda q: q.get("ext_regime") == "ext_c4"),
        ]:
            sub_qis = [qi for qi in sorted(qmap.keys()) if cond_fn(queries[qi])]
            if sub_qis:
                metrics[sub_key] = score_ranked_lists(
                    [[it["key"] for it in qmap[qi]] for qi in sub_qis],
                    [queries[qi]["key"] for qi in sub_qis],
                )
    metrics["LB_PROXY"] = compute_lb_proxy(metrics)
    return metrics


def _save_trials(new_trials: Dict[str, dict]) -> None:
    p = REPO_ROOT / "results" / "phase3_trials.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(p.read_text()) if p.is_file() else {}
    cur.update(new_trials)
    p.write_text(json.dumps(cur, indent=2) + "\n")


def _print_table(title: str, trials: Dict[str, dict]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Trial':44s} | {'c1_np':>6s} | {'c2_np':>6s} | {'c3_np':>6s} | "
        f"{'npl_c2':>6s} | {'ext_lg':>6s} | {'ext69':>6s} | {'ext_c4':>6s} | {'LB_PRX':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for nm, m in trials.items():
        print(
            f"{nm:44s} | "
            f"{m.get('np_hold_c1', {}).get('mrr25', 0.0):6.4f} | "
            f"{m.get('np_hold_c2', {}).get('mrr25', 0.0):6.4f} | "
            f"{m.get('np_hold_c3', {}).get('mrr25', 0.0):6.4f} | "
            f"{m.get('nplib_hold_c2', {}).get('mrr25', 0.0):6.4f} | "
            f"{m.get('ext_unseen_large', {}).get('mrr25', 0.0):6.4f} | "
            f"{m.get('ext_unseen_np_69', {}).get('mrr25', 0.0):6.4f} | "
            f"{m.get('ext_c4', {}).get('mrr25', 0.0):6.4f} | "
            f"{m.get('LB_PROXY', 0.0):6.4f}"
        )


def _compute_metfrag_uncovered(
    paths: dict,
    queries: Sequence[dict],
    fused_map: Dict[str, Dict[int, List[dict]]],
    sims: dict,
) -> Dict[int, Dict[str, float]]:
    """Compute lightweight MetFrag explain_score ONLY for queries lacking GLACIER & ICEBERG coverage."""
    pv, _ = load_e2_modules(paths["npx_ref"])
    uncovered_smis: Set[str] = set()
    uncovered_qis: Set[int] = set()
    for sname, qmap in fused_map.items():
        for qi, its in qmap.items():
            mid = queries[qi]["mid"]
            smis = [it["smiles"] for it in its[:25]]
            has_gl = sum(1 for s in smis if sims["gl"].get(mid, {}).get(s) is not None) >= 2
            has_ice = sum(1 for s in smis if sims["ice"].get(mid, {}).get(s) is not None) >= 2
            has_glp = sum(1 for s in smis if sims["gl_n1a"].get(mid, {}).get(s) is not None) >= 2
            if not (has_gl or has_ice or has_glp):
                uncovered_qis.add(qi)
                uncovered_smis.update(smis)
    if not uncovered_qis:
        return {}
    t0 = time.time()
    frag_map = {sm: pv.frag_masses_safe(sm) for sm in uncovered_smis}
    out: Dict[int, Dict[str, float]] = {}
    for qi in uncovered_qis:
        q = queries[qi]
        sps = [pv._clean(s["mz"], s["it"], pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, 1.0, False) for s in q["spectra"]]
        sps = [(np.asarray(x, float), np.asarray(y, float)) for x, y in sps if len(x)]
        mode_avg = float(np.mean([int(s.get("mode", 1)) for s in q["spectra"]]))
        sc_d: Dict[str, float] = {}
        for sname, qmap in fused_map.items():
            if qi in qmap:
                for it in qmap[qi][:25]:
                    sm = it["smiles"]
                    if sm not in sc_d and sm in frag_map and sps:
                        sc_d[sm] = max(pv.explain_score(frag_map[sm], x, y, mode=mode_avg, tol=pv.CFG.MZ_TOL) for x, y in sps)
        out[qi] = sc_d
    print(f"[MetFrag Fallback] Scored {len(uncovered_qis)} uncovered queries ({len(uncovered_smis)} SMILES) in {time.time() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 3b: Fast Two-Engine RRF + Simulator Weight + MetFrag Refinement
# ---------------------------------------------------------------------------
def run_phase3b(paths: dict, cache_dir: Path) -> None:
    from casmi import pool as poolmod

    t0 = time.time()
    pv, _ = load_e2_modules(paths["npx_ref"])
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    pc_cache = pickle.load(open(cache_dir / "pc106m_cache.pkl", "rb"))
    e2_cache = pickle.load(open(cache_dir / "e2_cache.pkl", "rb"))
    sims = pickle.load(open(cache_dir / "sims_e1_cache.pkl", "rb"))
    delta_p = cache_dir / "sims_fused_delta_cache.pkl"
    if delta_p.is_file():
        ds = pickle.load(open(delta_p, "rb"))
        for k in ("gl", "gl_n1a", "ice"):
            for mid, d in ds.get(k, {}).items():
                sims[k].setdefault(mid, {}).update(d)

    P = poolmod.Pool(str(paths["unified_work"]), load_frag=False, verbose=False)
    pool_keys = set(P.key)
    gl_fuse = _load_py("gl_fuse_p3b", paths["repro_assets"] / "casmi26-glacier" / "gl_fuse.py")

    e1_best = build_e1_merged_lists(
        queries, v1fe_cache, pc_cache, pool_keys,
        mu_pool_pop=0.15, lock_pool_pop_on_lib=True, pc_vec_name="trio",
        prior_cfg=PriorConfig(lam_pop=0.25, w_lsyn=0.5),
        merge_cfg=MergeConfig(rel_th=150.0, gentle_slots=(4, 8, 12, 16, 20, 24), max_k=45),
    )

    def _build_fused(alpha: float, k_rrf: float, w_pv: float = 0.88, fuse_n: int = 60):
        fm: Dict[str, Dict[int, List[dict]]] = {}
        e2m: Dict[Tuple[str, int], List[dict]] = {}
        for sn, qmap in e1_best.items():
            fm[sn] = {}
            for qi, e1_its in qmap.items():
                lib_max = v1fe_cache[sn][qi]["lib_max"]
                e2_its = _e2_ranked_items(e2_cache[sn][qi], mode="blend", w_pv=w_pv, b4plus=True, pv_mod=pv)
                e2m[(sn, qi)] = e2_its
                if lib_max >= 0.90:
                    fm[sn][qi] = e1_its[:fuse_n]
                else:
                    fm[sn][qi] = rrf_fuse_lists([(e1_its, alpha), (e2_its, 1.0 - alpha)], k=k_rrf, max_n=fuse_n, depth_per_list=40)
        return fm, e2m

    fused_060, e2m_060 = _build_fused(0.60, 3.0)
    mf_uncov = _compute_metfrag_uncovered(paths, queries, fused_060, sims)

    trials: Dict[str, dict] = {}
    configs = [
        ("P3-2d_a060_K3_gliceavg_l025", 0.60, 3.0, "gl_ice_avg", 0.25, 0.25, "none", 0.0),
        ("P3-2d_a060_K3_gliceavg_l035", 0.60, 3.0, "gl_ice_avg", 0.35, 0.35, "none", 0.0),
        ("P3-2d_a060_K3_gliceavg_l050", 0.60, 3.0, "gl_ice_avg", 0.50, 0.50, "none", 0.0),
        ("P3-2d_a060_K3_gliceavg_l050_mf015", 0.60, 3.0, "gl_ice_avg", 0.50, 0.50, "none", 0.15),
        ("P3-2d_a060_K3_gliceavg_l050_R2pre", 0.60, 3.0, "gl_ice_avg", 0.50, 0.50, "pre", 0.0),
        ("P3-2d_a060_K3_gliceavg_l050_R2post", 0.60, 3.0, "gl_ice_avg", 0.50, 0.50, "post", 0.0),
        ("P3-2d_a065_K3_gliceavg_l035", 0.65, 3.0, "gl_ice_avg", 0.35, 0.35, "none", 0.0),
        ("P3-2d_a065_K3_gliceavg_l050", 0.65, 3.0, "gl_ice_avg", 0.50, 0.50, "none", 0.0),
        ("P3-2d_a070_K3_gliceavg_l050", 0.70, 3.0, "gl_ice_avg", 0.50, 0.50, "none", 0.0),
        ("P3-2d_a075_K3_gliceavg_l050", 0.75, 3.0, "gl_ice_avg", 0.50, 0.50, "none", 0.0),
        ("P3-2d_a065_K3_gliceavg_l050_mf015", 0.65, 3.0, "gl_ice_avg", 0.50, 0.50, "none", 0.15),
        ("P3-2d_a060_K3_n1chal_l050", 0.60, 3.0, "n1_challenger", 0.50, 0.50, "none", 0.0),
        ("P3-2d_a060_K3_glfirst_l050", 0.60, 3.0, "gl_first_ice_fb", 0.50, 0.50, "none", 0.0),
        ("P3-2d_a055_K3_gliceavg_l050", 0.55, 3.0, "gl_ice_avg", 0.50, 0.50, "none", 0.0),
        ("P3-2d_a060_K4_gliceavg_l050", 0.60, 4.0, "gl_ice_avg", 0.50, 0.50, "none", 0.0),
    ]

    best_tag = None
    best_lb = -1.0
    best_lists = None
    fused_cache = {}
    for tag, alpha, k_rrf, r_mode, l_gl, l_ice, r2_mode, lam_mf in configs:
        if (alpha, k_rrf) not in fused_cache:
            fused_cache[(alpha, k_rrf)] = _build_fused(alpha, k_rrf)
        fm, e2m = fused_cache[(alpha, k_rrf)]
        out_m: Dict[str, Dict[int, List[dict]]] = {}
        for sn, qmap in fm.items():
            out_m[sn] = {}
            for qi, its in qmap.items():
                mid = queries[qi]["mid"]
                lib_max = v1fe_cache[sn][qi]["lib_max"]
                e2_its = e2m[(sn, qi)]
                cur = apply_rank2_insert(its, e2_its, lib_max, 0.90) if r2_mode == "pre" else list(its)
                cur = rerank_with_simulators(
                    cur, gl_fuse, sims["gl"].get(mid, {}), sims["ice"].get(mid, {}),
                    gl_proxy_scores=sims["gl_n1a"].get(mid, {}),
                    mode=r_mode, lam_gl=l_gl, lam_ice=l_ice, top_n=40,
                    use_rank_base_score=False, lib_max=lib_max, lib_lock_tau=0.90,
                )
                if lam_mf > 0 and qi in mf_uncov and lib_max < 0.90:
                    # Lightweight tie-breaker ONLY when no simulator covers the molecule
                    cur = rerank_with_simulators(
                        cur, gl_fuse, mf_uncov[qi], {},
                        mode="gl_first_ice_fb", lam_gl=lam_mf, lam_ice=0.0, top_n=25,
                        use_rank_base_score=False, lib_max=lib_max, lib_lock_tau=0.90,
                    )
                if r2_mode == "post":
                    cur = apply_rank2_insert(cur, e2_its, lib_max, 0.90)
                out_m[sn][qi] = cur
        res = eval_splits_full(queries, out_m)
        trials[tag] = res
        if res["LB_PROXY"] > best_lb:
            best_lb = res["LB_PROXY"]
            best_tag = tag
            best_lists = out_m

    # Save best_tag metadata alongside phase3_best_lists.pkl
    pickle.dump(dict(tag=best_tag, lists=best_lists), open(cache_dir / "phase3_best_lists.pkl", "wb"))
    _save_trials(trials)
    _print_table(f"PHASE 3b REFINEMENT ({time.time() - t0:.1f}s) | Best={best_tag}", trials)


def run_adaptive_alpha(paths: dict, cache_dir: Path) -> None:
    """Step 2: Fast Adaptive-Alpha RRF Fusion check (alpha_base=0.60 -> alpha_high when E1 top has |gen or E2 uncertain)."""
    from casmi import pool as poolmod

    t0 = time.time()
    pv, _ = load_e2_modules(paths["npx_ref"])
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    pc_cache = pickle.load(open(cache_dir / "pc106m_cache.pkl", "rb"))
    e2_cache = pickle.load(open(cache_dir / "e2_cache.pkl", "rb"))
    sims = pickle.load(open(cache_dir / "sims_e1_cache.pkl", "rb"))
    delta_p = cache_dir / "sims_fused_delta_cache.pkl"
    if delta_p.is_file():
        ds = pickle.load(open(delta_p, "rb"))
        for k in ("gl", "gl_n1a", "ice"):
            for mid, d in ds.get(k, {}).items():
                sims[k].setdefault(mid, {}).update(d)

    P = poolmod.Pool(str(paths["unified_work"]), load_frag=False, verbose=False)
    pool_keys = set(P.key)
    gl_fuse = _load_py("gl_fuse_p3e", paths["repro_assets"] / "casmi26-glacier" / "gl_fuse.py")

    e1_best = build_e1_merged_lists(
        queries, v1fe_cache, pc_cache, pool_keys,
        mu_pool_pop=0.15, lock_pool_pop_on_lib=True, pc_vec_name="trio",
        prior_cfg=PriorConfig(lam_pop=0.25, w_lsyn=0.5),
        merge_cfg=MergeConfig(rel_th=150.0, gentle_slots=(4, 8, 12, 16, 20, 24), max_k=45),
    )

    # Identify generated candidates per (split, qi) from v1fe_cache (pid < 0)
    gen_keys_by_sq: Dict[Tuple[str, int], Set[str]] = {}
    for sn, qmap in v1fe_cache.items():
        for qi, rec in qmap.items():
            gks = {k for k, pid in zip(rec.get("keys", []), rec.get("pids", [])) if int(pid) < 0}
            gen_keys_by_sq[(sn, qi)] = gks

    e2_items_map: Dict[Tuple[str, int], Tuple[List[dict], float]] = {}
    for sn, qmap in e2_cache.items():
        for qi, rec in qmap.items():
            its = _e2_ranked_items(rec, mode="blend", w_pv=0.88, b4plus=True, pv_mod=pv)
            top_pv = float(np.max(rec["sc_pv"])) if len(rec.get("sc_pv", [])) else 0.0
            e2_items_map[(sn, qi)] = (its, top_pv)

    # Use already-computed MF fallback cache or compute once
    fused_tmp = {
        sn: {
            qi: (e1_its[:60] if v1fe_cache[sn][qi]["lib_max"] >= 0.90 else rrf_fuse_lists([(e1_its, 0.60), (e2_items_map[(sn, qi)][0], 0.40)], k=3.0, max_n=60, depth_per_list=40))
            for qi, e1_its in qmap.items()
        }
        for sn, qmap in e1_best.items()
    }
    mf_uncov = _compute_metfrag_uncovered(paths, queries, fused_tmp, sims)

    trials: Dict[str, dict] = {}
    best_pareto_lb = -1.0
    best_pareto_tag = None
    best_pareto_lists = None

    configs = [
        ("P3-2e_fixed_a060_mf015", 0.60, 0.60, -1.0, False),
        ("P3-2e_fixed_a075_mf015", 0.75, 0.75, -1.0, False),
        ("P3-2e_adapt_gen3_a060_085", 0.60, 0.85, -1.0, True),
        ("P3-2e_adapt_gen3_a060_090", 0.60, 0.90, -1.0, True),
        ("P3-2e_adapt_e2_015_gen_a060_085", 0.60, 0.85, 0.15, True),
        ("P3-2e_adapt_e2_025_gen_a060_085", 0.60, 0.85, 0.25, True),
        ("P3-2e_adapt_e2_035_gen_a060_085", 0.60, 0.85, 0.35, True),
        ("P3-2e_adapt_e2_025_only_a060_085", 0.60, 0.85, 0.25, False),
    ]
    for tag, a_lo, a_hi, tau_e2, gen_boost in configs:
        out_m: Dict[str, Dict[int, List[dict]]] = {}
        n_boosted = 0
        for sn, qmap in e1_best.items():
            out_m[sn] = {}
            for qi, e1_its in qmap.items():
                lib_max = v1fe_cache[sn][qi]["lib_max"]
                if lib_max >= 0.90:
                    cur = list(e1_its[:60])
                else:
                    e2_its, top_pv = e2_items_map[(sn, qi)]
                    gks = gen_keys_by_sq[(sn, qi)]
                    has_gen_top3 = any(it["key"] in gks for it in e1_its[:3]) if gen_boost else False
                    low_e2 = (tau_e2 >= 0) and (top_pv < tau_e2)
                    alpha = a_hi if (has_gen_top3 or low_e2) else a_lo
                    if alpha > a_lo:
                        n_boosted += 1
                    cur = rrf_fuse_lists([(e1_its, alpha), (e2_its, 1.0 - alpha)], k=3.0, max_n=60, depth_per_list=40)
                mid = queries[qi]["mid"]
                cur = rerank_with_simulators(
                    cur, gl_fuse, sims["gl"].get(mid, {}), sims["ice"].get(mid, {}),
                    gl_proxy_scores=sims["gl_n1a"].get(mid, {}),
                    mode="gl_ice_avg", lam_gl=0.50, lam_ice=0.50, top_n=40,
                    use_rank_base_score=False, lib_max=lib_max, lib_lock_tau=0.90,
                )
                if qi in mf_uncov and lib_max < 0.90:
                    cur = rerank_with_simulators(
                        cur, gl_fuse, mf_uncov[qi], {},
                        mode="gl_first_ice_fb", lam_gl=0.15, lam_ice=0.0, top_n=25,
                        use_rank_base_score=False, lib_max=lib_max, lib_lock_tau=0.90,
                    )
                out_m[sn][qi] = cur
        res = eval_splits_full(queries, out_m)
        res["n_boosted"] = n_boosted
        trials[tag] = res
        # Check Pareto strength: require high LB_PROXY while keeping ext_lg >= 0.495
        if tag.startswith("P3-2e_adapt") and res["ext_unseen_large"]["mrr25"] >= 0.495 and res["LB_PROXY"] > best_pareto_lb:
            best_pareto_lb = res["LB_PROXY"]
            best_pareto_tag = tag
            best_pareto_lists = out_m

    _save_trials(trials)
    _print_table(f"ADAPTIVE-ALPHA FUSION ({time.time() - t0:.1f}s) | Best Pareto={best_pareto_tag}", trials)
    if best_pareto_lists is not None:
        p3_cur = pickle.load(open(cache_dir / "phase3_best_lists.pkl", "rb"))
        cur_lb = eval_splits_full(queries, p3_cur["lists"])["LB_PROXY"]
        if best_pareto_lb >= cur_lb - 0.002:
            pickle.dump(dict(tag=best_pareto_tag, lists=best_pareto_lists), open(cache_dir / "phase3_best_lists.pkl", "wb"))
            print(f"[AdaptiveAlpha] Promoted {best_pareto_tag} (LB_PROXY={best_pareto_lb:.4f} vs {cur_lb:.4f}) -> phase3_best_lists.pkl", flush=True)


# ---------------------------------------------------------------------------
# Phase 4: ExtLib, D-L1, FR 3-25, P5 Pilot
# ---------------------------------------------------------------------------
def run_phase4(paths: dict, cache_dir: Path, log_dir: Path) -> None:
    t0 = time.time()
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    p3_bundle = pickle.load(open(cache_dir / "phase3_best_lists.pkl", "rb"))
    base_lists = p3_bundle["lists"]
    trials: Dict[str, dict] = {}
    trials["P4_0_Phase3_Base"] = eval_splits_full(queries, base_lists)

    # 4A: Clean ExtLib Overlay (NIST-filtered GNPS + MassBank, zero MassBank leakage on mb queries)
    ext_p = cache_dir / "extlib_matches.pkl"
    if ext_p.is_file():
        ext_matches = pickle.load(open(ext_p, "rb"))
    else:
        ext_idx = ExtLibOverlay(paths, include_massbank=True)
        ext_matches = ext_idx.match_all_queries(queries, same_adduct_only=True, ppm_tol=10.0, min_peaks=4)
        pickle.dump(ext_matches, open(ext_p, "wb"))

    for tau1, tau2, ov_tau in [(0.80, 0.72, 0.95), (0.80, 0.72, 1.01), (0.85, 0.75, 0.95)]:
        out_m = {
            sn: {
                qi: apply_extlib_overlay(its, ext_matches.get(qi), lib_max=v1fe_cache[sn][qi]["lib_max"], tau1=tau1, tau2=tau2, override_lib_tau=ov_tau)
                for qi, its in qmap.items()
            }
            for sn, qmap in base_lists.items()
        }
        ev = eval_splits_full(queries, out_m)
        trials[f"P4-A_ExtLib_t{tau1}_{tau2}_ov{ov_tau}"] = ev
    # Subsplit hit diagnostics on ExtLib
    for sub in ("ext_unseen_np", "fraghub_unseen", "massbank_unseen"):
        sqis = [i for i, q in enumerate(queries) if q.get("subsplit") == sub]
        nh = sum(1 for qi in sqis if ext_matches.get(qi) is not None and ext_matches[qi][2] >= 0.72)
        nh_t = sum(1 for qi in sqis if ext_matches.get(qi) is not None and ext_matches[qi][2] >= 0.72 and ext_matches[qi][0] == queries[qi]["key"])
        print(f"  [ExtLib Subsplit] {sub} (N={len(sqis)}): hits>=0.72={nh}, correct={nh_t}", flush=True)

    # 4B: D-L1 Network Overlay
    dl1_mod = _load_py("x21_dl1_mod", Path(paths["x21_layers"]) / "x21_nnet_dl1.py")
    dl1_cache_p = cache_dir / "dl1_precomp.pkl"
    if dl1_cache_p.is_file():
        dl1_bundle = pickle.load(open(dl1_cache_p, "rb"))
    else:
        lib, structures, sid_libmask = build_dl1_library_from_spec_cache(paths, dl1_mod)
        split_qis = {sn: sorted(qmap.keys()) for sn, qmap in base_lists.items()}
        panel_inputs = precompute_dl1_panel_inputs(queries, split_qis, lib, sid_libmask, dl1_mod)
        dl1_bundle = dict(structures=structures, panel_inputs=panel_inputs)
        pickle.dump(dl1_bundle, open(dl1_cache_p, "wb"))

    for arm, lam, lock1 in [("D", 0.35, True), ("D", 0.20, True), ("D", 0.35, False)]:
        out_m = {
            sn: apply_dl1_to_split(
                qmap, queries, dl1_bundle["panel_inputs"][sn], dl1_bundle["structures"],
                dl1_mod, arm=arm, lam=lam, lock1=lock1, max_cand=25,
            )
            for sn, qmap in base_lists.items()
        }
        trials[f"P4-B_DL1_{arm}_l{lam}_lock{int(lock1)}"] = eval_splits_full(queries, out_m)

    # 4C: FR 3-25 Learned Fragment Reranker
    fr_cache_p = cache_dir / "fr325_scores.pkl"
    if fr_cache_p.is_file():
        fr_scores = pickle.load(open(fr_cache_p, "rb"))
    else:
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        fr_mod, ff, nets = load_fr325(paths, device=dev)
        lp = log_dir / "gpu_p4_fr325.csv"
        with GPUMonitor(lp, interval_sec=2):
            fr_scores = score_fr325_lists(queries, base_lists, fr_mod, ff, nets, device=dev, max_cand=25)
        summ = summarize_gpu_log(lp)
        print(f"[FR 3-25] GPU Telemetry: {json.dumps(summ)}", flush=True)
        _update_gpu_telemetry("phase4_fr325", summ)
        pickle.dump(fr_scores, open(fr_cache_p, "wb"))
        del nets
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for w, keep in [(1.5, 2), (2.0, 2), (3.0, 2), (2.0, 1)]:
        out_m = {}
        for sn, qmap in base_lists.items():
            out_m[sn] = {}
            for qi, its in qmap.items():
                ck = (qi, tuple(it["smiles"] for it in its[:25]))
                sc = fr_scores.get(ck)
                out_m[sn][qi] = apply_fr325_to_items(its, sc, w=w, keep=keep, max_cand=25) if sc is not None else list(its)
        trials[f"P4-C_FR325_w{w}_keep{keep}"] = eval_splits_full(queries, out_m)

    # 4D: P5 Transformable-First Analog Tail Pilot (strictly on np_hold_c3 & ext_unseen_large)
    e1_fp_preds = pickle.load(open(cache_dir / "e1_fp_preds.pkl", "rb"))
    p5_res = run_p5_pilot_on_c3_and_ext(paths, queries, e1_fp_preds, base_lists, n_threads=4)
    p5_sub = dict(base_lists)
    p5_sub["np_hold_c3"] = p5_res["results"]["np_hold_c3"]["lists"]
    p5_sub["ext_unseen_large"] = p5_res["results"]["ext_unseen_large"]["lists"]
    p5_eval = eval_splits_full(queries, p5_sub)
    p5_eval["pilot_timing_s"] = p5_res["total_s"]
    p5_eval["changed_counts"] = {k: v["changed"] for k, v in p5_res["results"].items()}
    trials["P4-D_P5Tail_Pilot_c3_ext"] = p5_eval
    print(f"[P5 Pilot] c3 changed={p5_eval['changed_counts']['np_hold_c3']}, ext changed={p5_eval['changed_counts']['ext_unseen_large']}, total_s={p5_res['total_s']}", flush=True)

    _save_trials(trials)
    _print_table(f"PHASE 4 INDIVIDUAL LAYER ABLATIONS ({time.time() - t0:.1f}s)", trials)


# ---------------------------------------------------------------------------
# Phase 5: APRIOR, NPX, E180X 1.1, UNIQ 1.1, Formula Guard
# ---------------------------------------------------------------------------
def run_phase5(paths: dict, cache_dir: Path) -> None:
    t0 = time.time()
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    e1_fp_preds = pickle.load(open(cache_dir / "e1_fp_preds.pkl", "rb"))
    base_lists = pickle.load(open(cache_dir / "phase3_best_lists.pkl", "rb"))["lists"]

    holdout_sids = {int(q["sid"]) for q in queries if q["panel"] in ("np_hold", "nplib_hold") and int(q["sid"]) >= 0}
    holdout_keys = {str(q["key"]) for q in queries if q["panel"] in ("np_hold", "nplib_hold", "ext_unseen_large")}
    holdout_iks = {str(q["ik14"]) for q in queries if q["panel"] in ("np_hold", "nplib_hold", "ext_unseen_large")}

    # Precompute / load RDKit candidate descriptors
    feat_p = cache_dir / "cand_rdkit_feats.pkl"
    feat_cache = pickle.load(open(feat_p, "rb")) if feat_p.is_file() else {}
    cand_smis = [it["smiles"] for qmap in base_lists.values() for its in qmap.values() for it in its[:25]]
    missing = [s for s in cand_smis if s not in feat_cache]
    if missing:
        feat_cache.update(featurize_smiles_batch(missing, workers=4))
        pickle.dump(feat_cache, open(feat_p, "wb"))

    # 5A: APRIOR (leak-free!)
    ap_p = cache_dir / "aprior_bundle.pkl"
    if ap_p.is_file():
        ap_bundle = pickle.load(open(ap_p, "rb"))
    else:
        ap_bundle = train_aprior_models(paths, holdout_sids=holdout_sids, n_train=80000, workers=4, feat_cache=feat_cache)
        pickle.dump(feat_cache, open(feat_p, "wb"))
        pickle.dump(ap_bundle, open(ap_p, "wb"))

    ap_scores = score_aprior_candidates(queries, base_lists, ap_bundle, feat_cache)
    trials: Dict[str, dict] = {}
    trials["P5_0_Phase3_Base"] = eval_splits_full(queries, base_lists)

    for lam_ap, keep1 in [(0.35, False), (0.50, False), (0.50, True), (0.70, False)]:
        out_m = {
            sn: {
                qi: apply_prior_rerank(
                    its, ap_scores[sn][qi], lam=lam_ap, keep1=keep1,
                    lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90,
                )
                for qi, its in qmap.items()
            }
            for sn, qmap in base_lists.items()
        }
        trials[f"P5-A_APRIOR_l{lam_ap}_k1{int(keep1)}"] = eval_splits_full(queries, out_m)

    # 5B: NPX (leak-free!) + E180X 1.1
    npx_p = cache_dir / "npx_bundle.pkl"
    if npx_p.is_file():
        npx_bundle = pickle.load(open(npx_p, "rb"))
    else:
        npx_bundle = train_npx_model(paths, holdout_keys=holdout_keys, holdout_iks=holdout_iks, n_per_class=35000, workers=4, feat_cache=feat_cache)
        pickle.dump(feat_cache, open(feat_p, "wb"))
        pickle.dump(npx_bundle, open(npx_p, "wb"))

    all_cands_25 = sorted({it["smiles"] for qmap in base_lists.values() for its in qmap.values() for it in its[:25] if it["smiles"] in feat_cache})
    X_npx = np.stack([feat_cache[s] for s in all_cands_25], axis=0).astype(np.float32)
    npx_prob_map = {s: float(p) for s, p in zip(all_cands_25, npx_bundle["model"].predict_proba(X_npx)[:, 1])}

    for lam_npx, gamma, keep1 in [(0.25, 1.5, False), (0.35, 1.5, False), (0.35, 2.0, False), (0.35, 1.5, True)]:
        out_m = {}
        for sn, qmap in base_lists.items():
            out_m[sn] = {}
            for qi, its in qmap.items():
                pr = [float(npx_prob_map.get(it["smiles"], 0.5)) ** gamma for it in its[:25]]
                out_m[sn][qi] = apply_prior_rerank(
                    its, pr, lam=lam_npx, keep1=keep1,
                    lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90,
                )
        trials[f"P5-B_NPX_l{lam_npx}_g{gamma}_k1{int(keep1)}"] = eval_splits_full(queries, out_m)

    synth_keys = build_e180x_synthetic_keys(paths)
    for keep1 in (False, True):
        out_m = {
            sn: {
                qi: apply_e180x_demotion(
                    its, synth_keys, keep1=keep1,
                    lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90,
                )
                for qi, its in qmap.items()
            }
            for sn, qmap in base_lists.items()
        }
        trials[f"P5-B_E180X11_k1{int(keep1)}"] = eval_splits_full(queries, out_m)

    # 5C: UNIQ 1.1 & Formula Guard pilot
    out_uniq = {
        sn: apply_uniq_11(qmap, lib_max_by_qi={qi: v1fe_cache[sn][qi]["lib_max"] for qi in qmap}, lib_lock_tau=0.95)
        for sn, qmap in base_lists.items()
    }
    trials["P5-C_UNIQ11"] = eval_splits_full(queries, out_uniq)

    _, els_A, _, elm_A = e1_fp_preds["per_model"]["A"]
    out_fg = {}
    for sn, qmap in base_lists.items():
        out_fg[sn] = {}
        for qi, its in qmap.items():
            m0, m1 = e1_fp_preds["m_spans"][qi]
            s0, s1 = e1_fp_preds["s_spans"][qi]
            el_vec = np.clip(np.exp(0.5 * (els_A[s0:s1].mean(0) + elm_A[m0:m1].mean(0))) - 1.0, 0.0, 60.0)
            out_fg[sn][qi] = apply_element_formula_guard(its, el_vec, lib_max=v1fe_cache[sn][qi]["lib_max"], lam=0.5)
    trials["P5-C_FormulaGuard_Pilot"] = eval_splits_full(queries, out_fg)

    _save_trials(trials)
    _print_table(f"PHASE 5 CHEMICAL & DOMAIN PRIORS ({time.time() - t0:.1f}s)", trials)
    print("\n  [Phase 5 External Subsplits: ext69 (NP) vs massbank vs fraghub]")
    for nm, m in trials.items():
        print(
            f"  {nm:36s} | ext69={m.get('ext_unseen_np_69', {}).get('mrr25', 0.0):.4f} "
            f"| mb={m.get('massbank_unseen', {}).get('mrr25', 0.0):.4f} "
            f"| fh={m.get('fraghub_unseen', {}).get('mrr25', 0.0):.4f}"
        )


# ---------------------------------------------------------------------------
# Phase 6: Cross-Modal Neural Scorers (4 Models) & VT0 + VTLP Pilot
# ---------------------------------------------------------------------------
def run_phase6(paths: dict, cache_dir: Path, log_dir: Path) -> None:
    t0 = time.time()
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    base_lists = pickle.load(open(cache_dir / "phase3_best_lists.pkl", "rb"))["lists"]

    nn_cache_p = cache_dir / "neural_scorers_cache.pkl"
    if nn_cache_p.is_file():
        nn_bundle = pickle.load(open(nn_cache_p, "rb"))
    else:
        lp = log_dir / "gpu_p6_neural_scorers.csv"
        with GPUMonitor(lp, interval_sec=2):
            nn_bundle = score_candidates_with_all_scorers(queries, base_lists, paths, workers=4, top_n=40)
        summ = summarize_gpu_log(lp)
        print(f"[NeuralScorers] GPU Telemetry: {json.dumps(summ)}", flush=True)
        _update_gpu_telemetry("phase6_neural_scorers", summ)
        pickle.dump(nn_bundle, open(nn_cache_p, "wb"))

    scores_m = nn_bundle["scores"]
    trials: Dict[str, dict] = {}
    trials["P6_0_Phase3_Base"] = eval_splits_full(queries, base_lists)

    # Standalone neural scorer rerank & blends (note: timstof is clean on ALL; v8/own/x1full valid strictly on ext_unseen_large!)
    weight_configs = [
        ("timstof_only", {"timstof": 1.0}),
        ("v8_only", {"v8": 1.0}),
        ("own_only", {"own": 1.0}),
        ("x1full_only", {"x1full": 1.0}),
        ("ens3_ext", {"v8": 0.50, "own": 0.25, "x1full": 0.25}),
        ("ens4_all", {"v8": 0.375, "own": 0.175, "x1full": 0.175, "timstof": 0.275}),
    ]
    for cfg_nm, w_dict in weight_configs:
        for lam_nn in (0.4, 0.8, 1.2):
            out_m = {}
            for sn, qmap in base_lists.items():
                out_m[sn] = {}
                for qi, its in qmap.items():
                    top = its[:40]
                    nn_sc = combine_neural_scorer_dicts(scores_m, w_dict, qi, [it["smiles"] for it in top])
                    out_m[sn][qi] = apply_prior_rerank(
                        its, nn_sc, lam=lam_nn, keep1=False,
                        lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90, max_cand=40,
                    )
            trials[f"P6-A_{cfg_nm}_lam{lam_nn}"] = eval_splits_full(queries, out_m)

    # Also test 3-way RRF: Base + Neural Ensemble
    for w_nn in (0.20, 0.35, 0.50):
        for cfg_nm, w_dict in [("ens4", {"v8": 0.375, "own": 0.175, "x1full": 0.175, "timstof": 0.275}), ("timstof", {"timstof": 1.0})]:
            out_m = {}
            for sn, qmap in base_lists.items():
                out_m[sn] = {}
                for qi, its in qmap.items():
                    if v1fe_cache[sn][qi]["lib_max"] >= 0.90:
                        out_m[sn][qi] = list(its)
                        continue
                    top = list(its[:40])
                    nn_sc = combine_neural_scorer_dicts(scores_m, w_dict, qi, [it["smiles"] for it in top])
                    nn_order = np.argsort(-nn_sc, kind="stable")
                    nn_its = [top[int(i)] for i in nn_order]
                    out_m[sn][qi] = rrf_fuse_lists([(top, 1.0), (nn_its, w_nn)], k=3.0, max_n=60, depth_per_list=40)
            trials[f"P6-A_RRF_{cfg_nm}_wnn{w_nn}"] = eval_splits_full(queries, out_m)

    # 6B: VT0 + VTLP Pilot on out-of-DB ext_c4 (N=47) + np_hold_c3 (N=120) + full ext_unseen_large
    vt0_pilot_p = cache_dir / "vt0_pilot_scores.pkl"
    pilot_qis = sorted(
        {qi for qi in base_lists["np_hold_c3"]}
        | {qi for qi in base_lists["ext_unseen_large"]}
    )
    if vt0_pilot_p.is_file():
        vt_bundle = pickle.load(open(vt0_pilot_p, "rb"))
    else:
        vt = VT0Overlay(paths)
        by_qi, uniq_smis = vt.retrieve_for_queries(queries, pilot_qis, ppm_tol=10.0, max_cand_per_query=1200)
        lp = log_dir / "gpu_p6_vt0_pilot.csv"
        vt_weights = {"v8": 0.375, "own": 0.125, "x1full": 0.125, "timstof": 0.20}
        vt_cands = vt.score_vt_candidates(
            queries, pilot_qis, by_qi, uniq_smis, paths,
            scorer_weights=vt_weights, w_lp=0.25, workers=4, gpu_log_path=lp,
        )
        summ = summarize_gpu_log(lp)
        print(f"[VT0 Pilot] GPU Telemetry: {json.dumps(summ)}", flush=True)
        _update_gpu_telemetry("phase6_vt0_pilot", summ)
        vt_bundle = dict(cands=vt_cands, weights=vt_weights)
        pickle.dump(vt_bundle, open(vt0_pilot_p, "wb"))

    # Measure VT0 Recall on ext_c4 and np_hold_c3
    for pname, cond in [
        ("ext_c4", lambda qi: queries[qi].get("ext_regime") == "ext_c4"),
        ("np_hold_c3", lambda qi: qi in base_lists["np_hold_c3"]),
        ("ext_unseen_large", lambda qi: qi in base_lists["ext_unseen_large"]),
    ]:
        sub_q = [qi for qi in pilot_qis if cond(qi)]
        in_vt_all = sum(1 for qi in sub_q if queries[qi]["key"] in {it["key"] for it in vt_bundle["cands"].get(qi, [])})
        in_vt_10 = sum(1 for qi in sub_q if queries[qi]["key"] in {it["key"] for it in vt_bundle["cands"].get(qi, [])[:10]})
        print(f"[VT0 Pool Recall] {pname} (N={len(sub_q)}): top10={in_vt_10}/{len(sub_q)}, all_retrieved={in_vt_all}/{len(sub_q)}", flush=True)

    for fill_rng, c1_m, k_m in [
        ((3, 8), 999.0, 10),
        ((3, 12), 999.0, 10),
        ((3, 8), 1.25, 10),
        ((3, 12), 1.50, 10),
    ]:
        out_m = copy.deepcopy(base_lists)
        for sn in ("np_hold_c3", "ext_unseen_large"):
            for qi, its in out_m[sn].items():
                db_nn = {m_n: scores_m[m_n].get(qi, {}) for m_n in vt_bundle["weights"]}
                out_m[sn][qi] = apply_vt0_overlay(
                    its,
                    vt_bundle["cands"].get(qi, []),
                    nn_scores_by_model=db_nn,
                    scorer_weights=vt_bundle["weights"],
                    lib_max=v1fe_cache[sn][qi]["lib_max"],
                    lib_lock_tau=0.85,
                    fill_range=fill_rng,
                    k_max=k_m,
                    c1_margin=c1_m,
                )
        trials[f"P6-B_VT0_fill{fill_rng[0]}-{fill_rng[1]}_c1_{c1_m}"] = eval_splits_full(queries, out_m)

    _save_trials(trials)
    _print_table(f"PHASE 6 NEURAL SCORERS & VT0 ({time.time() - t0:.1f}s)", trials)


# ---------------------------------------------------------------------------
# Dual-Track Sequential Cumulative Stacked Pipeline (Track A: Algorithmic Core, Track B: With ExtLib)
# ---------------------------------------------------------------------------
def _apply_best_winners_stack(paths: dict, cache_dir: Path) -> None:
    """Apply promoted Phase 3b/4/5/6 winners sequentially in two clean tracks:
    Track A (Algorithmic Core - no ExtLib) and Track B (Full Production - with ExtLib).
    """
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    e1_fp_preds = pickle.load(open(cache_dir / "e1_fp_preds.pkl", "rb"))
    p3_bundle = pickle.load(open(cache_dir / "phase3_best_lists.pkl", "rb"))
    base_lists = p3_bundle["lists"]

    # Ensure neural_scorers_cache covers ALL SMILES in current phase3_best_lists.pkl (in case Adaptive-Alpha surfaced new ones)
    nn_cache_p = cache_dir / "neural_scorers_cache.pkl"
    nn_bundle = pickle.load(open(nn_cache_p, "rb"))
    scores_m = nn_bundle["scores"]
    need_nn = any(
        it["smiles"] not in scores_m["v8"].get(qi, {})
        for qmap in base_lists.values()
        for qi, its in qmap.items()
        for it in its[:40]
    )
    if need_nn:
        print("[Stack] Re-scoring newly surfaced top-40 candidates across all 4 neural scorers...", flush=True)
        nn_bundle = score_candidates_with_all_scorers(queries, base_lists, paths, workers=4, top_n=40)
        scores_m = nn_bundle["scores"]
        pickle.dump(nn_bundle, open(nn_cache_p, "wb"))

    # Preload cached layer artifacts
    ext_matches = pickle.load(open(cache_dir / "extlib_matches.pkl", "rb"))
    dl1_mod = _load_py("x21_dl1_stack", Path(paths["x21_layers"]) / "x21_nnet_dl1.py")
    dl1_bundle = pickle.load(open(cache_dir / "dl1_precomp.pkl", "rb"))
    fr_cache_p = cache_dir / "fr325_scores.pkl"
    fr_scores = pickle.load(open(fr_cache_p, "rb"))
    feat_cache = pickle.load(open(cache_dir / "cand_rdkit_feats.pkl", "rb"))
    npx_bundle = pickle.load(open(cache_dir / "npx_bundle.pkl", "rb"))
    synth_keys = build_e180x_synthetic_keys(paths)
    _, els_A, _, elm_A = e1_fp_preds["per_model"]["A"]

    # Pre-featurize any new top-25 candidate SMILES for NPX / Formula Guard
    cand_smis_all = sorted({it["smiles"] for qmap in base_lists.values() for its in qmap.values() for it in its[:25]})
    missing_f = [s for s in cand_smis_all if s not in feat_cache]
    if missing_f:
        feat_cache.update(featurize_smiles_batch(missing_f, workers=4))
        pickle.dump(feat_cache, open(cache_dir / "cand_rdkit_feats.pkl", "wb"))
    avail_smis = [s for s in cand_smis_all if s in feat_cache]
    npx_probs = (
        {s: float(p) for s, p in zip(avail_smis, npx_bundle["model"].predict_proba(np.stack([feat_cache[s] for s in avail_smis]).astype(np.float32))[:, 1])}
        if avail_smis else {}
    )

    fr_runner = {"loaded": None}

    def _run_track(track_name: str, use_extlib: bool) -> Tuple[Dict[str, Dict[int, List[dict]]], Dict[str, dict]]:
        cur = copy.deepcopy(base_lists)
        t_trials: Dict[str, dict] = {}
        prev_m = eval_splits_full(queries, cur)
        t_trials[f"{track_name}_0_Phase3({p3_bundle['tag']})"] = prev_m

        def _gate(step_name: str, cand: Dict[str, Dict[int, List[dict]]]) -> Dict[str, Dict[int, List[dict]]]:
            nonlocal prev_m
            m = eval_splits_full(queries, cand)
            t_trials[step_name] = m
            d_ext = m["ext_unseen_large"]["mrr25"] - prev_m["ext_unseen_large"]["mrr25"]
            d_lb = m["LB_PROXY"] - prev_m["LB_PROXY"]
            d_c2 = m["np_hold_c2"]["mrr25"] - prev_m["np_hold_c2"]["mrr25"]
            keep = (d_lb >= 0.0003 or d_ext >= 0.0010) and d_ext >= -0.0015 and d_c2 >= -0.0020
            print(f"  [{track_name}] {step_name}: d_LB={d_lb:+.4f}, d_ext={d_ext:+.4f}, d_c2={d_c2:+.4f} -> {'PROMOTE' if keep else 'SKIP'}", flush=True)
            if keep:
                prev_m = m
                return cand
            return cur

        if use_extlib:
            cand_ext = {
                sn: {
                    qi: apply_extlib_overlay(its, ext_matches.get(qi), lib_max=v1fe_cache[sn][qi]["lib_max"], tau1=0.85, tau2=0.75, override_lib_tau=0.95)
                    for qi, its in qmap.items()
                }
                for sn, qmap in cur.items()
            }
            cur = _gate(f"{track_name}_1_ExtLib", cand_ext)

        # Neural Scorers: test both timstof-clean and ens4_all (lam=0.4 / 0.6 / 0.8), keep best ens4 if positive
        cand_ts = {
            sn: {
                qi: apply_prior_rerank(
                    its, combine_neural_scorer_dicts(scores_m, {"timstof": 1.0}, qi, [it["smiles"] for it in its[:40]]),
                    lam=0.4, keep1=False, lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90, max_cand=40,
                )
                for qi, its in qmap.items()
            }
            for sn, qmap in cur.items()
        }
        t_trials[f"{track_name}_diag_timstof_l04"] = eval_splits_full(queries, cand_ts)

        w_ens4 = {"v8": 0.375, "own": 0.175, "x1full": 0.175, "timstof": 0.275}
        best_nn_cand, best_nn_l, best_nn_sc = None, 0.4, -1.0
        for l_try in (0.4, 0.6, 0.8):
            c_try = {
                sn: {
                    qi: apply_prior_rerank(
                        its, combine_neural_scorer_dicts(scores_m, w_ens4, qi, [it["smiles"] for it in its[:40]]),
                        lam=l_try, keep1=False, lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90, max_cand=40,
                    )
                    for qi, its in qmap.items()
                }
                for sn, qmap in cur.items()
            }
            ev_t = eval_splits_full(queries, c_try)
            sc = ev_t["ext_unseen_large"]["mrr25"] + 0.5 * ev_t["LB_PROXY"]
            if sc > best_nn_sc:
                best_nn_sc, best_nn_l, best_nn_cand = sc, l_try, c_try
        cur = _gate(f"{track_name}_2_NeuralEns4_l{best_nn_l}", best_nn_cand)

        # D-L1 (try lock0 vs lock1, keep better)
        best_dl1, best_dl1_lock, best_dl1_sc = None, False, -1.0
        for lk in (False, True):
            c_try = {
                sn: apply_dl1_to_split(qmap, queries, dl1_bundle["panel_inputs"][sn], dl1_bundle["structures"], dl1_mod, arm="D", lam=0.35, lock1=lk, max_cand=25)
                for sn, qmap in cur.items()
            }
            ev_t = eval_splits_full(queries, c_try)
            sc = ev_t["ext_unseen_large"]["mrr25"] + ev_t["LB_PROXY"]
            if sc > best_dl1_sc:
                best_dl1_sc, best_dl1_lock, best_dl1 = sc, lk, c_try
        cur = _gate(f"{track_name}_3_DL1_lock{int(best_dl1_lock)}", best_dl1)

        # FR 3-25 on current top-25 lists
        missing_fr = [
            (sn, qi) for sn, qmap in cur.items() for qi, its in qmap.items()
            if len(its) > 2 and (qi, tuple(it["smiles"] for it in its[:25])) not in fr_scores
        ]
        if missing_fr:
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            if fr_runner["loaded"] is None:
                fr_runner["loaded"] = load_fr325(paths, device=dev)
            fr_mod, ff, nets = fr_runner["loaded"]
            sub_lists: Dict[str, Dict[int, List[dict]]] = {}
            for sn, qi in missing_fr:
                sub_lists.setdefault(sn, {})[qi] = cur[sn][qi]
            fr_scores.update(score_fr325_lists(queries, sub_lists, fr_mod, ff, nets, device=dev, max_cand=25))
            pickle.dump(fr_scores, open(fr_cache_p, "wb"))

        best_fr, best_fr_tag, best_fr_sc = None, "", -1.0
        for w_fr, keep_fr in [(3.0, 2), (2.0, 1)]:
            c_try = {}
            for sn, qmap in cur.items():
                c_try[sn] = {}
                for qi, its in qmap.items():
                    sc = fr_scores.get((qi, tuple(it["smiles"] for it in its[:25])))
                    c_try[sn][qi] = apply_fr325_to_items(its, sc, w=w_fr, keep=keep_fr, max_cand=25) if sc is not None else list(its)
            ev_t = eval_splits_full(queries, c_try)
            sc_v = ev_t["ext_unseen_large"]["mrr25"] + ev_t["LB_PROXY"]
            if sc_v > best_fr_sc:
                best_fr_sc, best_fr_tag, best_fr = sc_v, f"w{w_fr}_k{keep_fr}", c_try
        cur = _gate(f"{track_name}_4_FR325_{best_fr_tag}", best_fr)

        # Formula Guard (FPNet P, S, F, Cl, Br, I)
        cand_fg = {}
        for sn, qmap in cur.items():
            cand_fg[sn] = {}
            for qi, its in qmap.items():
                m0, m1 = e1_fp_preds["m_spans"][qi]
                s0, s1 = e1_fp_preds["s_spans"][qi]
                el_vec = np.clip(np.exp(0.5 * (els_A[s0:s1].mean(0) + elm_A[m0:m1].mean(0))) - 1.0, 0.0, 60.0)
                cand_fg[sn][qi] = apply_element_formula_guard(its, el_vec, lib_max=v1fe_cache[sn][qi]["lib_max"], lam=0.5)
        cur = _gate(f"{track_name}_5_FormulaGuard", cand_fg)

        # E180X 1.1
        cand_e180 = {
            sn: {
                qi: apply_e180x_demotion(its, synth_keys, keep1=False, lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90)
                for qi, its in qmap.items()
            }
            for sn, qmap in cur.items()
        }
        cur = _gate(f"{track_name}_6_E180X11", cand_e180)

        # Gentle NPX check (lam=0.15, gamma=1.5, keep1=True)
        cand_npx = {
            sn: {
                qi: apply_prior_rerank(
                    its, [float(npx_probs.get(it["smiles"], 0.5)) ** 1.5 for it in its[:25]],
                    lam=0.15, keep1=True, lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90,
                )
                for qi, its in qmap.items()
            }
            for sn, qmap in cur.items()
        }
        cur = _gate(f"{track_name}_7_NPX_l015_k1", cand_npx)

        # UNIQ 1.1
        cand_uniq = {
            sn: apply_uniq_11(qmap, lib_max_by_qi={qi: v1fe_cache[sn][qi]["lib_max"] for qi in qmap}, lib_lock_tau=0.95)
            for sn, qmap in cur.items()
        }
        cur = _gate(f"{track_name}_8_UNIQ11", cand_uniq)
        return cur, t_trials

    all_saved = json.loads((REPO_ROOT / "results" / "phase3_trials.json").read_text())
    anchor_trials = {
        k: all_saved[k]
        for k in ("P3-1a_PR1_exact_repro", "P3-1b_fix_bug1_bug2_lock", "P3-1c_trio_rel150_syn05_6slots")
        if k in all_saved
    }

    final_A, trials_A = _run_track("StackA_NoExtLib", use_extlib=False)
    final_B, trials_B = _run_track("StackB_FullProd", use_extlib=True)

    pickle.dump(dict(track_a=final_A, track_b=final_B), open(cache_dir / "phase6_final_stack_lists.pkl", "wb"))
    merged = {}
    merged.update(trials_A)
    merged.update(trials_B)
    _save_trials(merged)
    _print_table("TRACK A: ALGORITHMIC CORE (NO EXTLIB)", {**anchor_trials, **trials_A})
    _print_table("TRACK B: FULL PRODUCTION PIPELINE (WITH CLEAN EXTLIB)", {**anchor_trials, **trials_B})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase3b", action="store_true")
    ap.add_argument("--phase3b_adapt", action="store_true")
    ap.add_argument("--phase4", action="store_true")
    ap.add_argument("--phase5", action="store_true")
    ap.add_argument("--phase6", action="store_true")
    ap.add_argument("--stack", action="store_true")
    args = ap.parse_args()

    paths = load_v2_asset_paths(REPO_ROOT)
    setup_v4b_imports(paths["v4b_models"])
    cache_dir = REPO_ROOT / "work" / "v2_eval_cache"
    log_dir = REPO_ROOT / "work" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.phase3b:
        run_phase3b(paths, cache_dir)
    if args.phase3b_adapt:
        run_adaptive_alpha(paths, cache_dir)
    if args.phase4:
        run_phase4(paths, cache_dir, log_dir)
    if args.phase5:
        run_phase5(paths, cache_dir)
    if args.phase6:
        run_phase6(paths, cache_dir, log_dir)
    if args.stack:
        _apply_best_winners_stack(paths, cache_dir)


if __name__ == "__main__":
    main()
