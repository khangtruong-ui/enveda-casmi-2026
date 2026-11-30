"""Phase 3 Runner: Engine 2 (B4+ pool + pv/ours rankers) & Two-Engine Metric-Identity RRF Fusion."""

from __future__ import annotations

import argparse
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

from src.engine2 import (
    batch_predict_e2_fps,
    build_e2_index,
    build_e2_pool,
    fit_or_load_e2_rankers,
    load_e2_library,
    load_e2_modules,
    score_e2_batch,
)
from src.eval_v2_suite import (
    compute_lb_proxy,
    load_v2_asset_paths,
    score_ranked_lists,
    setup_v4b_imports,
)
from src.fusion import (
    apply_rank2_insert,
    build_n1a_proxy_raw_df,
    rerank_with_simulators,
    rrf_fuse_lists,
)
from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pubchem_channel import MergeConfig, PriorConfig
from src.run_phase3_engine1_fixes import (
    _run_sim_sharded,
    _update_gpu_telemetry,
    build_e1_merged_lists,
    eval_splits_dict,
)


def _e2_ranked_items(
    rec: dict,
    mode: str = "blend",
    w_pv: float = 0.88,
    b4plus: bool = True,
    pv_mod=None,
) -> List[dict]:
    """Convert cached Engine 2 top-union dict into deduplicated ranked item list."""
    if not rec or not rec.get("smiles"):
        return []
    src = rec["src"]
    keep = np.ones(len(src), dtype=bool) if b4plus else ((src == 0) | (src == 3))
    idx_k = np.flatnonzero(keep)
    if len(idx_k) == 0:
        return []

    sc_pv = rec["sc_pv"][idx_k]
    sc_ours = rec["sc_ours"][idx_k]
    if mode == "pv":
        sc = sc_pv
    elif mode == "ours":
        sc = sc_ours
    else:
        ra = 1.0 - pv_mod._rank_norm(sc_pv)
        rb = 1.0 - pv_mod._rank_norm(sc_ours)
        sc = w_pv * ra + (1.0 - w_pv) * rb + 1e-6 * sc_pv

    order = np.argsort(-sc, kind="stable")
    seen: Set[str] = set()
    out: List[dict] = []
    for j in order:
        ii = int(idx_k[j])
        sk = rec["keys"][ii]
        if not sk or sk in seen:
            continue
        seen.add(sk)
        out.append(
            dict(
                smiles=rec["smiles"][ii],
                key=sk,
                formula=rec["formulas"][ii],
                score=float(sc[j]),
                source="e2",
            )
        )
    return out


# ---------------------------------------------------------------------------
# Small Pilot (N=20 queries)
# ---------------------------------------------------------------------------
def run_smoke_e2(paths: dict, cache_dir: Path) -> None:
    t0 = time.time()
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    np_idxs = [i for i, q in enumerate(queries) if q["panel"] == "np_hold"][:10]
    ext_idxs = [i for i, q in enumerate(queries) if q["panel"] == "ext_unseen_large" and q.get("ext_regime") == "ext_c2"][:10]
    sub_idxs = np_idxs + ext_idxs
    sub_qs = [queries[i] for i in sub_idxs]

    pv, pv_fp = load_e2_modules(paths["npx_ref"])
    L, st = load_e2_library(paths["unified_work"])
    pool = build_e2_pool(paths, st)
    I = build_e2_index(L, pool, pv)

    e2_fps = batch_predict_e2_fps([q["spectra"] for q in sub_qs], paths, pv_fp, batch_size=64)
    rk_bundle = fit_or_load_e2_rankers(paths, cache_path=cache_dir / "e2_rankers.pkl")
    regimes = ["c2"] * 10 + ["b2"] * 10
    res = score_e2_batch(
        sub_qs, L, I, pool, e2_fps, rk_bundle, pv, paths["npx_ref"],
        regimes=regimes, workers=4, lazy_fp_cache=cache_dir / "e2_train_fp_subset.npz",
    )

    np_ranked = [[it["key"] for it in _e2_ranked_items(res[i], mode="blend", pv_mod=pv)] for i in range(10)]
    np_truth = [sub_qs[i]["key"] for i in range(10)]
    np_ours = [[it["key"] for it in _e2_ranked_items(res[i], mode="ours", pv_mod=pv)] for i in range(10)]
    ext_ranked = [[it["key"] for it in _e2_ranked_items(res[i], mode="blend", pv_mod=pv)] for i in range(10, 20)]
    ext_truth = [sub_qs[i]["key"] for i in range(10, 20)]

    print(f"\n=== E2 SMOKE PILOT (N=20, {time.time() - t0:.1f}s) ===")
    print("  np_hold_c2 (N=10, blend):", score_ranked_lists(np_ranked, np_truth))
    print("  np_hold_c2 (N=10, ours-clean):", score_ranked_lists(np_ours, np_truth))
    print("  ext_c2     (N=10, blend):", score_ranked_lists(ext_ranked, ext_truth))


# ---------------------------------------------------------------------------
# Full 5-Panel Engine 2 Cache
# ---------------------------------------------------------------------------
def step_cache_e2(paths: dict, cache_dir: Path, log_dir: Path) -> None:
    out_path = cache_dir / "e2_cache.pkl"
    if out_path.is_file():
        print(f"[E2 Cache] {out_path} already exists, skipping.", flush=True)
        return

    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    pv, pv_fp = load_e2_modules(paths["npx_ref"])

    fp_path = cache_dir / "e2_fp_preds.pkl"
    if fp_path.is_file():
        e2_fps = pickle.load(open(fp_path, "rb"))
    else:
        log_path = log_dir / "gpu_p3_e2_fp.csv"
        with GPUMonitor(log_path, interval_sec=2):
            e2_fps = batch_predict_e2_fps([q["spectra"] for q in queries], paths, pv_fp, batch_size=128)
        summ = summarize_gpu_log(log_path)
        print(f"[E2 FP] GPU telemetry: {json.dumps(summ)}", flush=True)
        _update_gpu_telemetry("phase3_e2_fp_cache", summ)
        pickle.dump(e2_fps, open(fp_path, "wb"))

    L, st = load_e2_library(paths["unified_work"])
    pool = build_e2_pool(paths, st)
    I = build_e2_index(L, pool, pv)
    rk_bundle = fit_or_load_e2_rankers(paths, cache_path=cache_dir / "e2_rankers.pkl")

    panel_map = {p: [i for i, q in enumerate(queries) if q["panel"] == p] for p in set(q["panel"] for q in queries)}
    split_specs = [
        ("np_hold_c1", panel_map["np_hold"], "c1"),
        ("np_hold_c2", panel_map["np_hold"], "c2"),
        ("np_hold_c3", panel_map["np_hold"], "c3"),
        ("nplib_hold_c1", panel_map["nplib_hold"], "c1"),
        ("nplib_hold_c2", panel_map["nplib_hold"], "c2"),
        ("ext_unseen_large", panel_map["ext_unseen_large"], "b2"),
    ]

    e2_cache: Dict[str, Dict[int, dict]] = {}
    ana_cache: Dict[str, list] = {}
    for sname, idxs, reg in split_specs:
        sub_qs = [queries[i] for i in idxs]
        sub_fps = {
            "pv": [e2_fps["pv"][i] for i in idxs],
            "ours": [e2_fps["ours"][i] for i in idxs],
        }
        drops = [{q["key"], q["ik14"]} for q in sub_qs] if reg == "c3" else None
        raw_res = score_e2_batch(
            sub_qs, L, I, pool, sub_fps, rk_bundle, pv, paths["npx_ref"],
            regimes=[reg] * len(sub_qs),
            drop_keys_list=drops,
            workers=4,
            lazy_fp_cache=cache_dir / "e2_train_fp_subset.npz",
            ana_cache=ana_cache,
        )
        e2_cache[sname] = {idxs[j]: raw_res[j] for j in range(len(idxs))}

    pickle.dump(e2_cache, open(out_path, "wb"))
    print(f"[E2 Cache] Saved {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Delta Simulator Cache for Newly Surfaced Fused Top-40 Candidates + tims_ft3 Pilot
# ---------------------------------------------------------------------------
def _ensure_fused_sims(
    paths: dict,
    cache_dir: Path,
    log_dir: Path,
    queries: List[dict],
    fused_by_split: Dict[str, Dict[int, List[dict]]],
    sims: dict,
) -> dict:
    from src.pretrained_pipeline import _load_py_module

    ice_fuse = _load_py_module("ice_fuse_p3", paths["repro_assets"] / "casmi26-iceberg" / "fuse.py")
    raw_df = pd.read_parquet(cache_dir / "raw_spectra.parquet")

    missing_cands: Dict[str, Set[str]] = {}
    for sname, qmap in fused_by_split.items():
        for qi, its in qmap.items():
            mid = queries[qi]["mid"]
            cs = ice_fuse.ice_candidates([x["smiles"] for x in its], [x["formula"] for x in its], top_n=40)
            gl_d = sims["gl"].get(mid, {})
            ic_d = sims["ice"].get(mid, {})
            for s in cs:
                if (s not in gl_d) or (s not in ic_d):
                    missing_cands.setdefault(mid, set()).add(s)

    delta_path = cache_dir / "sims_fused_delta_cache.pkl"
    if delta_path.is_file():
        d_sims = pickle.load(open(delta_path, "rb"))
        for k in ("gl", "gl_n1a", "ice"):
            for mid, d in d_sims.get(k, {}).items():
                sims[k].setdefault(mid, {}).update(d)
        # Recompute still missing
        still_missing: Dict[str, Set[str]] = {}
        for mid, cset in missing_cands.items():
            gl_d = sims["gl"].get(mid, {})
            ic_d = sims["ice"].get(mid, {})
            rem = {s for s in cset if (s not in gl_d) or (s not in ic_d)}
            if rem:
                still_missing[mid] = rem
        missing_cands = still_missing

    if missing_cands:
        cands_by_mid = {m: sorted(list(s)) for m, s in missing_cands.items()}
        print(f"[Fused Sims] Running delta GLACIER/ICEBERG for {len(cands_by_mid)} mids ({sum(len(v) for v in cands_by_mid.values()):,} pairs)", flush=True)
        sim_work = cache_dir / "_sim_work_fused"
        raw_n1a = build_n1a_proxy_raw_df(raw_df)
        log_path = log_dir / "gpu_p3_sims_fused_delta.csv"
        with GPUMonitor(log_path, interval_sec=2):
            gl_d = _run_sim_sharded("glacier", paths["repro_assets"], raw_df, cands_by_mid, sim_work, budget_per_gpu_s=1800.0)
            gln_d = _run_sim_sharded("glacier", paths["repro_assets"], raw_n1a, cands_by_mid, sim_work / "n1a", budget_per_gpu_s=900.0) if len(raw_n1a) else {}
            ice_d = _run_sim_sharded("iceberg", paths["repro_assets"], raw_df, cands_by_mid, sim_work, budget_per_gpu_s=1800.0)
        _update_gpu_telemetry("phase3_fused_delta_sims", summarize_gpu_log(log_path))
        pickle.dump(dict(gl=gl_d, gl_n1a=gln_d, ice=ice_d), open(delta_path, "wb"))
        for k, d_new in (("gl", gl_d), ("gl_n1a", gln_d), ("ice", ice_d)):
            for mid, d in d_new.items():
                sims[k].setdefault(mid, {}).update(d)
    return sims


# ---------------------------------------------------------------------------
# Phase 3 Trials: E2 Standalone + RRF Fusion + Rank-2 Insert + Simulators
# ---------------------------------------------------------------------------
def run_fusion_trials(paths: dict, cache_dir: Path, log_dir: Path) -> None:
    from casmi import pool as poolmod
    from src.pretrained_pipeline import _load_py_module

    pv, _ = load_e2_modules(paths["npx_ref"])
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    pc_cache = pickle.load(open(cache_dir / "pc106m_cache.pkl", "rb"))
    e2_cache = pickle.load(open(cache_dir / "e2_cache.pkl", "rb"))
    sims = pickle.load(open(cache_dir / "sims_e1_cache.pkl", "rb"))
    P = poolmod.Pool(str(paths["unified_work"]), load_frag=False, verbose=False)
    pool_keys = set(P.key)
    gl_fuse = _load_py_module("gl_fuse_p3", paths["repro_assets"] / "casmi26-glacier" / "gl_fuse.py")

    trials: Dict[str, dict] = {}

    # 1. Engine 2 Standalone Ablations (COCONUT+Train vs B4+, pv vs ours vs blend)
    for tag, mode, b4p, w_pv in [
        ("P3-2a_E2_coco_train_blend", "blend", False, 0.88),
        ("P3-2a_E2_B4plus_pv", "pv", True, 0.88),
        ("P3-2a_E2_B4plus_ours_clean", "ours", True, 0.88),
        ("P3-2a_E2_B4plus_blend_w088", "blend", True, 0.88),
    ]:
        res = {
            sn: {
                qi: _e2_ranked_items(rec, mode=mode, w_pv=w_pv, b4plus=b4p, pv_mod=pv)
                for qi, rec in qmap.items()
            }
            for sn, qmap in e2_cache.items()
        }
        trials[tag] = eval_splits_dict(queries, res)

    # Best Engine-1 (+ PubChem) list from Phase 2
    e1_best = build_e1_merged_lists(
        queries, v1fe_cache, pc_cache, pool_keys,
        mu_pool_pop=0.15, lock_pool_pop_on_lib=True, pc_vec_name="trio",
        prior_cfg=PriorConfig(lam_pop=0.25, w_lsyn=0.5),
        merge_cfg=MergeConfig(rel_th=150.0, gentle_slots=(4, 8, 12, 16, 20, 24), max_k=45),
    )

    # 2. Pre-simulator Two-Engine RRF Sweep (alpha, K, fuse_n, w_pv)
    for alpha, k_rrf, fuse_n, w_pv, r2_ins in [
        (0.60, 3.0, 40, 0.88, False),
        (0.55, 3.0, 40, 0.88, False),
        (0.65, 3.0, 40, 0.88, False),
        (0.60, 2.5, 60, 0.88, False),
        (0.60, 3.0, 60, 0.80, False),
        (0.60, 3.0, 60, 0.88, True),
    ]:
        tag = f"P3-2b_RRF_a{alpha}_K{k_rrf}_N{fuse_n}_wpv{w_pv}" + ("_R2" if r2_ins else "")
        fused_m: Dict[str, Dict[int, List[dict]]] = {}
        for sn, qmap in e1_best.items():
            fused_m[sn] = {}
            for qi, e1_its in qmap.items():
                lib_max = v1fe_cache[sn][qi]["lib_max"]
                e2_its = _e2_ranked_items(e2_cache[sn][qi], mode="blend", w_pv=w_pv, b4plus=True, pv_mod=pv)
                if lib_max >= 0.90:
                    fused = e1_its[:fuse_n]
                else:
                    fused = rrf_fuse_lists([(e1_its, alpha), (e2_its, 1.0 - alpha)], k=k_rrf, max_n=fuse_n, depth_per_list=40)
                    if r2_ins:
                        fused = apply_rank2_insert(fused, e2_its, lib_max=lib_max, lib_tau=0.90)
                fused_m[sn][qi] = fused
        trials[tag] = eval_splits_dict(queries, fused_m)

    # 3. Fused (alpha=0.60, K=3.0, N=60) + Delta Simulators + N1-Challenger + Rank-2 Insert
    fused_base = {}
    e2_items_cache: Dict[Tuple[str, int], List[dict]] = {}
    for sn, qmap in e1_best.items():
        fused_base[sn] = {}
        for qi, e1_its in qmap.items():
            lib_max = v1fe_cache[sn][qi]["lib_max"]
            e2_its = _e2_ranked_items(e2_cache[sn][qi], mode="blend", w_pv=0.88, b4plus=True, pv_mod=pv)
            e2_items_cache[(sn, qi)] = e2_its
            if lib_max >= 0.90:
                fused_base[sn][qi] = e1_its[:60]
            else:
                fused_base[sn][qi] = rrf_fuse_lists([(e1_its, 0.60), (e2_its, 0.40)], k=3.0, max_n=60, depth_per_list=40)

    sims = _ensure_fused_sims(paths, cache_dir, log_dir, queries, fused_base, sims)

    for tag, r_mode, lam_gl, lam_ice, r2_mode in [
        ("P3-2c_Fused_gl_ice_avg_w05", "gl_ice_avg", 0.5, 0.5, "none"),
        ("P3-2c_Fused_gl_first_ice_fb_w10", "gl_first_ice_fb", 1.0, 1.0, "none"),
        ("P3-2c_Fused_n1_challenger_w10", "n1_challenger", 1.0, 1.0, "none"),
        ("P3-2c_Fused_n1_challenger_w10_R2pre", "n1_challenger", 1.0, 1.0, "pre"),
        ("P3-2c_Fused_n1_challenger_w10_R2post", "n1_challenger", 1.0, 1.0, "post"),
    ]:
        out_m: Dict[str, Dict[int, List[dict]]] = {}
        for sn, qmap in fused_base.items():
            out_m[sn] = {}
            for qi, its in qmap.items():
                mid = queries[qi]["mid"]
                lib_max = v1fe_cache[sn][qi]["lib_max"]
                e2_its = e2_items_cache[(sn, qi)]
                cur = apply_rank2_insert(its, e2_its, lib_max, 0.90) if r2_mode == "pre" else list(its)
                cur = rerank_with_simulators(
                    cur, gl_fuse,
                    sims["gl"].get(mid, {}),
                    sims["ice"].get(mid, {}),
                    gl_proxy_scores=sims["gl_n1a"].get(mid, {}),
                    mode=r_mode, lam_gl=lam_gl, lam_ice=lam_ice, top_n=40,
                    use_rank_base_score=False,  # clean RRF score!
                    lib_max=lib_max, lib_lock_tau=0.90,
                )
                if r2_mode == "post":
                    cur = apply_rank2_insert(cur, e2_its, lib_max, 0.90)
                out_m[sn][qi] = cur
        trials[tag] = eval_splits_dict(queries, out_m)

    # Save best fused lists before Plan Review #1 for Phase 4 post-fusion layers!
    pickle.dump(fused_base, open(cache_dir / "fused_rrf_base.pkl", "wb"))

    print("\n=== PHASE 3 (ENGINE 2 + TWO-ENGINE RRF FUSION + SIMULATORS) SUMMARY ===")
    hdr = f"{'Trial':42s} | {'c1_np':>6s} | {'c2_np':>6s} | {'c3_np':>6s} | {'npl_c2':>6s} | {'ext_lg':>6s} | {'ext69':>6s} | {'LB_PRX':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for nm, m in trials.items():
        print(
            f"{nm:42s} | {m['np_hold_c1']['mrr25']:6.4f} | {m['np_hold_c2']['mrr25']:6.4f} | "
            f"{m['np_hold_c3']['mrr25']:6.4f} | {m.get('nplib_hold_c2', {}).get('mrr25', 0.0):6.4f} | "
            f"{m['ext_unseen_large']['mrr25']:6.4f} | "
            f"{m.get('ext_unseen_np_69', {}).get('mrr25', 0.0):6.4f} | {m['LB_PROXY']:6.4f}"
        )

    out_json = REPO_ROOT / "results" / "phase3_trials.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(out_json.read_text()) if out_json.is_file() else {}
    cur.update(trials)
    out_json.write_text(json.dumps(cur, indent=2) + "\n")
    print(f"\nSaved {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-e2", action="store_true")
    ap.add_argument("--cache-e2", action="store_true")
    ap.add_argument("--run-fusion", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    paths = load_v2_asset_paths(REPO_ROOT)
    setup_v4b_imports(paths["v4b_models"])
    cache_dir = REPO_ROOT / "work" / "v2_eval_cache"
    log_dir = REPO_ROOT / "work" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_e2:
        run_smoke_e2(paths, cache_dir)
    if args.all or args.cache_e2:
        step_cache_e2(paths, cache_dir, log_dir)
    if args.all or args.run_fusion:
        run_fusion_trials(paths, cache_dir, log_dir)


if __name__ == "__main__":
    main()
