"""Run Trials 4, 5, and 6: Cross-modal SpecMol rerankers, parallel dual-GPU GLACIER+ICEBERG simulators,
and final ensemble calibration & post-processing verification.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_pretrained_pipeline import score_ranked_lists
from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pretrained_pipeline import (
    CrossModalScorer,
    _load_py_module,
    load_asset_paths,
    run_simulators_parallel,
)
from src.pubchem_channel import MergeConfig, PriorConfig, PubChemChannel, merge_main_and_pubchem
from src.run_ablation_trials import (
    _z_arr,
    build_main_list_items,
    compute_cand_fz,
    load_caches,
    query_logit_vec,
)


def build_merged_top_lists(
    cache: dict,
    pc_chan: PubChemChannel,
    w_ens_fz: float,
    mu_pool_pop: float,
    prior_cfg: PriorConfig,
    merge_cfg: MergeConfig,
    max_k: int = 60,
) -> Tuple[dict, dict]:
    """Build merged Top-`max_k` candidate item lists for B1 (np_hold c1,c2,c3; nplib_hold; syn_hold) and B2."""
    P = cache["P"]
    queries = cache["queries"]
    fp_preds = cache["fp_preds"]
    v1fe_cache = cache["v1fe_cache"]
    pc_cache = cache["pc_cache"]
    pool_pop = cache["pool_pop"]

    mcfg_60 = MergeConfig(
        lib_tau=merge_cfg.lib_tau,
        rel_th=merge_cfg.rel_th,
        s_promo=merge_cfg.s_promo,
        pop_promo=merge_cfg.pop_promo,
        s_early=merge_cfg.s_early,
        agg_slots=merge_cfg.agg_slots,
        gentle_slots=merge_cfg.gentle_slots,
        max_k=max_k,
    )

    def _build_one(qi: int, regime: Optional[str], fp_models: Sequence[str], is_b2: bool):
        q = queries[qi]
        rec = v1fe_cache["b2" if is_b2 else regime][qi]
        tk = q["key"]

        base_sc = rec["rk_score"].astype(np.float64) if len(rec["pid"]) else np.zeros(0, dtype=np.float64)
        z_ens = query_logit_vec(fp_preds, qi, fp_models, standardize_models=True)
        fz_ens = compute_cand_fz(rec, z_ens, P) if len(rec["pid"]) else np.zeros(0, dtype=np.float32)
        comb_sc = (_z_arr(base_sc) + w_ens_fz * _z_arr(fz_ens)) if (w_ens_fz > 0 and len(base_sc) > 1) else base_sc

        main_items, best_pool_fz = build_main_list_items(
            rec, comb_sc, pool_pop, mu_pool_pop=mu_pool_pop, top_n=max_k, fz_for_rel=fz_ens
        )
        pc_res = pc_chan.rank_shortlist(
            pc_cache[qi],
            z_vec=z_ens,
            prior_cfg=prior_cfg,
            exclude_keys=pc_chan.pool_keys,
            truth_key=tk if (regime == "c3" or is_b2) else None,
            top_k=max_k,
            compute_sk=True,
        )
        lib_max = float(rec["info"].get("lib_max", 0.0))
        merged = merge_main_and_pubchem(main_items, pc_res, lib_max, best_pool_fz, cfg=mcfg_60)
        # Assign monotonic base score preserving exact merged order (for downstream rerankers)
        for rank_idx, item in enumerate(merged):
            item["merged_rank_score"] = float(len(merged) - rank_idx)
        return merged

    b1_lists = {}
    for reg in ("c1", "c2", "c3"):
        b1_lists[reg] = {}
        for qi, q in enumerate(queries):
            if q["benchmark"] != "b1":
                continue
            fp_m = ("A", "B", "D", "D2", "fold0", "fold1", "fold2", "fold3", "fold4") if q["split"] == "np_hold" else ("A", "B", "D", "D2")
            b1_lists[reg][qi] = _build_one(qi, reg, fp_m, is_b2=False)

    b2_lists = {}
    b2_m = ("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4")
    for qi, q in enumerate(queries):
        if q["benchmark"] == "b2":
            b2_lists[qi] = _build_one(qi, None, b2_m, is_b2=True)

    return b1_lists, b2_lists


def eval_lists(queries: List[dict], lists_by_qi: Dict[int, List[dict]], idxs: List[int]) -> dict:
    preds = [[it["key"] for it in lists_by_qi[qi]] for qi in idxs]
    truths = [queries[qi]["key"] for qi in idxs]
    return score_ranked_lists(preds, truths)


def rerank_items_whole(items: List[dict], score_map: Dict[str, float], w: float) -> List[dict]:
    if len(items) < 2 or not score_map or w == 0.0:
        return items
    base = np.array([it["merged_rank_score"] for it in items], dtype=np.float64)
    vals = np.array([score_map.get(it["key"], np.nan) for it in items], dtype=np.float64)
    ok = np.isfinite(vals)
    if ok.sum() < 2 or vals[ok].std() <= 1e-9:
        return items
    vz = np.zeros_like(vals)
    vz[ok] = (vals[ok] - vals[ok].mean()) / vals[ok].std()
    comb = _z_arr(base) + w * vz
    order = np.argsort(-comb, kind="stable")
    return [items[i] for i in order]


def rerank_items_within_formula(
    items: List[dict],
    score_maps: Sequence[Dict[str, Optional[float]]],
    lams: Sequence[float],
    gl_fuse_mod,
    top_n: int = 60,
) -> List[dict]:
    if len(items) < 2:
        return items
    smis = [it["smiles"] for it in items]
    keys = [it["key"] for it in items]
    scores = [it["merged_rank_score"] for it in items]
    formulas = [it["formula"] for it in items]
    order = gl_fuse_mod.rerank_multi(smis, keys, scores, formulas, list(score_maps), list(lams), top_n=top_n)
    return [items[i] for i in order]


def main() -> None:
    t0 = time.time()
    paths = load_asset_paths(REPO_ROOT)
    cache_dir = REPO_ROOT / "work" / "eval_cache"
    trials_path = REPO_ROOT / "results" / "pretrained_trials.json"
    trials = json.loads(trials_path.read_text())
    promo = trials["promoted_after_trial3"]

    cache = load_caches(cache_dir, paths)
    P = cache["P"]
    queries = cache["queries"]
    cm_enc = cache["cm_enc"]
    raw_df = cache["raw_df"]
    pc_chan = PubChemChannel(paths["pop_prior_view"], P.bits, set(P.key), device="cuda")

    pcfg = PriorConfig(**promo["prior_cfg"])
    mcfg = MergeConfig(s_promo=5.5, pop_promo=4.0, s_early=4.5)
    b1_lists, b2_lists = build_merged_top_lists(
        cache,
        pc_chan,
        w_ens_fz=promo["w_ens_fz"],
        mu_pool_pop=promo["mu_pool_pop"],
        prior_cfg=pcfg,
        merge_cfg=mcfg,
        max_k=60,
    )

    np_idxs = [i for i, q in enumerate(queries) if q["split"] == "np_hold"]
    ext_idxs = [i for i, q in enumerate(queries) if q["split"] == "ext_unseen_np"]
    e180_idxs = [i for i, q in enumerate(queries) if q["split"] == "e180_unseen"]

    gl_fuse = _load_py_module("gl_fuse", paths["repro_assets"] / "casmi26-glacier" / "gl_fuse.py")
    ice_fuse = _load_py_module("ice_fuse", paths["repro_assets"] / "casmi26-iceberg" / "fuse.py")

    # =========================================================================
    # TRIAL 4: Cross-Modal Contrastive Rerankers (spec2mol + spec2mol-r)
    # =========================================================================
    print("\n=== TRIAL 4: Scoring Top-60 Merged Candidates with spec2mol + spec2mol-r ===", flush=True)
    gpu_t4_log = REPO_ROOT / "work" / "logs" / "gpu_trial4_spec2mol.csv"
    with GPUMonitor(gpu_t4_log, interval_sec=2):
        cms = CrossModalScorer(paths["repro_assets"], use_spec2mol=True, use_spec2mol_r=True, device="cuda:0")
        s2m_b1 = {}
        for reg in ("c2", "c3"):
            s2m_b1[reg] = {}
            for qi in np_idxs:
                items = b1_lists[reg][qi]
                smis = [it["smiles"] for it in items]
                pids = [it.get("pid", -1) for it in items]
                sc_full = cms.score_candidates_full(cm_enc["full"][qi], smis, P, cand_pids=pids)
                s2m_b1[reg][qi] = {it["key"]: float(v) for it, v in zip(items, sc_full) if np.isfinite(v)}

        s2m_b2 = {}
        s2mr_b2 = {}
        for qi in ext_idxs + e180_idxs:
            items = b2_lists[qi]
            smis = [it["smiles"] for it in items]
            pids = [it.get("pid", -1) for it in items]
            sc_full = cms.score_candidates_full(cm_enc["full"][qi], smis, P, cand_pids=pids)
            sc_r = cms.score_candidates_r(cm_enc["r"][qi], smis)
            s2m_b2[qi] = {it["key"]: float(v) for it, v in zip(items, sc_full) if np.isfinite(v)}
            s2mr_b2[qi] = {it["key"]: float(v) for it, v in zip(items, sc_r) if np.isfinite(v)}
        del cms
        torch.cuda.empty_cache()

    t4_sweep = {}
    base_m = {
        "c2_np": eval_lists(queries, b1_lists["c2"], np_idxs)["mrr25"],
        "c3_np": eval_lists(queries, b1_lists["c3"], np_idxs)["mrr25"],
        "ext": eval_lists(queries, b2_lists, ext_idxs)["mrr25"],
        "e180": eval_lists(queries, b2_lists, e180_idxs)["mrr25"],
    }
    print("  [Trial 4 Base]", base_m, flush=True)
    t4_sweep["base"] = base_m

    for mode in ("whole", "within_formula"):
        for w_f, w_r in [(0.15, 0.0), (0.25, 0.0), (0.40, 0.0), (0.20, 0.15), (0.25, 0.25), (0.0, 0.25)]:
            tag = f"{mode}_f{w_f}_r{w_r}"
            if mode == "whole":
                c2_np = eval_lists(queries, {qi: rerank_items_whole(b1_lists["c2"][qi], s2m_b1["c2"][qi], w_f) for qi in np_idxs}, np_idxs)
                c3_np = eval_lists(queries, {qi: rerank_items_whole(b1_lists["c3"][qi], s2m_b1["c3"][qi], w_f) for qi in np_idxs}, np_idxs)
                ext_r = eval_lists(queries, {qi: rerank_items_whole(rerank_items_whole(b2_lists[qi], s2m_b2[qi], w_f), s2mr_b2[qi], w_r) for qi in ext_idxs}, ext_idxs)
                e180_r = eval_lists(queries, {qi: rerank_items_whole(rerank_items_whole(b2_lists[qi], s2m_b2[qi], w_f), s2mr_b2[qi], w_r) for qi in e180_idxs}, e180_idxs)
            else:
                c2_np = eval_lists(queries, {qi: rerank_items_within_formula(b1_lists["c2"][qi], [s2m_b1["c2"][qi]], [w_f], gl_fuse, top_n=60) for qi in np_idxs}, np_idxs)
                c3_np = eval_lists(queries, {qi: rerank_items_within_formula(b1_lists["c3"][qi], [s2m_b1["c3"][qi]], [w_f], gl_fuse, top_n=60) for qi in np_idxs}, np_idxs)
                ext_r = eval_lists(queries, {qi: rerank_items_within_formula(b2_lists[qi], [s2m_b2[qi], s2mr_b2[qi]], [w_f, w_r], gl_fuse, top_n=60) for qi in ext_idxs}, ext_idxs)
                e180_r = eval_lists(queries, {qi: rerank_items_within_formula(b2_lists[qi], [s2m_b2[qi], s2mr_b2[qi]], [w_f, w_r], gl_fuse, top_n=60) for qi in e180_idxs}, e180_idxs)
            row = dict(c2_np=c2_np["mrr25"], c3_np=c3_np["mrr25"], ext=ext_r["mrr25"], e180=e180_r["mrr25"])
            t4_sweep[tag] = row
            print(f"  [Trial 4] {tag:24s} -> {row}", flush=True)
    trials["trial4_cross_modal_spec2mol"] = t4_sweep

    # Select best Trial 4 setting (if any beats base across both np and b2)
    best_t4_tag = max(
        t4_sweep.keys(),
        key=lambda k: t4_sweep[k]["c2_np"] + t4_sweep[k]["c3_np"] + t4_sweep[k]["ext"] + t4_sweep[k]["e180"],
    )
    print(f"  -> Best Trial 4: {best_t4_tag} ({t4_sweep[best_t4_tag]})", flush=True)

    # Apply best Trial 4 (or keep base if best_t4_tag == 'base') before Trial 5
    def _apply_t4(items, qi, reg, is_b2):
        if best_t4_tag == "base":
            return items
        parts = best_t4_tag.split("_")
        mode = parts[0] if parts[0] == "whole" else "within"
        w_f = float(parts[-2][1:])
        w_r = float(parts[-1][1:])
        if not is_b2:
            if mode == "whole":
                out = rerank_items_whole(items, s2m_b1[reg][qi], w_f)
            else:
                out = rerank_items_within_formula(items, [s2m_b1[reg][qi]], [w_f], gl_fuse, top_n=60)
        else:
            if mode == "whole":
                out = rerank_items_whole(rerank_items_whole(items, s2m_b2[qi], w_f), s2mr_b2[qi], w_r)
            else:
                out = rerank_items_within_formula(items, [s2m_b2[qi], s2mr_b2[qi]], [w_f, w_r], gl_fuse, top_n=60)
        for rank_idx, it in enumerate(out):
            it["merged_rank_score"] = float(len(out) - rank_idx)
        return out

    b1_t4 = {reg: {qi: _apply_t4([dict(x) for x in b1_lists[reg][qi]], qi, reg, False) for qi in np_idxs} for reg in ("c2", "c3")}
    b2_t4 = {qi: _apply_t4([dict(x) for x in b2_lists[qi]], qi, None, True) for qi in ext_idxs + e180_idxs}

    # =========================================================================
    # TRIAL 5: Parallel Dual-GPU GLACIER + ICEBERG Forward Simulators
    # =========================================================================
    print("\n=== TRIAL 5: Parallel Dual-GPU GLACIER + ICEBERG Simulators ===", flush=True)
    # Build combined simulator input across np_hold(c2, c3) + ext_unseen_np + e180_unseen
    # To prevent duplicate molecule_ids across c2 and c3 for np_hold, use prefixed mids
    sim_rows = []
    cands_by_sim_id = {}
    sim_id_map = {}  # (tag, qi) -> sim_id
    for tag, lists_dict, idxs in [
        ("c2_np", b1_t4["c2"], np_idxs),
        ("c3_np", b1_t4["c3"], np_idxs),
        ("b2", b2_t4, ext_idxs + e180_idxs),
    ]:
        for qi in idxs:
            q = queries[qi]
            items = lists_dict[qi]
            cand_smis = ice_fuse.ice_candidates([it["smiles"] for it in items], [it["formula"] for it in items], top_n=40)
            if not cand_smis:
                continue
            has_pos_cov = any(s["mode"] > 0 and s["adduct"] in ("[M+H]+", "[M+Na]+") for s in q["spectra"])
            if not has_pos_cov:
                continue
            sid_str = f"{tag}__{q['mid']}"
            sim_id_map[(tag, qi)] = sid_str
            cands_by_sim_id[sid_str] = cand_smis
            q_sub = raw_df[raw_df["molecule_id"] == q["mid"]]
            for _, r in q_sub.iterrows():
                rr = r.to_dict()
                rr["molecule_id"] = sid_str
                sim_rows.append(rr)

    sim_raw_df = pd.DataFrame(sim_rows)
    print(f"  [Trial 5] Simulator workload: {len(cands_by_sim_id)} covered queries, {sum(len(v) for v in cands_by_sim_id.values())} isomer candidates", flush=True)

    gpu_t5_log = REPO_ROOT / "work" / "logs" / "gpu_trial5_simulators.csv"
    sim_workdir = REPO_ROOT / "work" / "trial5_sim"
    with GPUMonitor(gpu_t5_log, interval_sec=2):
        gl_out, ice_out = run_simulators_parallel(
            paths["repro_assets"],
            sim_raw_df,
            cands_by_sim_id,
            sim_workdir,
            budget_gl_s=900.0,
            budget_ice_s=900.0,
            use_site="none",
            any_rdkit=True,
        )
    gl_meta = json.loads((sim_workdir / "gl_work" / "gl_out.json.meta.json").read_text())
    ice_meta = json.loads((sim_workdir / "ice_work" / "ice_out.json.meta.json").read_text())
    print("  [Trial 5] GLACIER meta:", {k: gl_meta.get(k) for k in ("status", "n_mols_covered", "n_mols_scored", "n_scored", "seconds", "pred_per_s")})
    print("  [Trial 5] ICEBERG meta:", {k: ice_meta.get(k) for k in ("status", "n_mols_covered", "n_mols_scored", "n_scored", "seconds", "pred_per_s")})

    t5_sweep = {}
    for top_n in (30, 40):
        for lam_gl, lam_ice in [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (0.35, 0.35), (0.6, 0.4)]:
            if top_n == 30 and (lam_gl, lam_ice) in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5)):
                continue
            tag_res = {}
            for name, ldict, idxs, stag in [
                ("c2_np", b1_t4["c2"], np_idxs, "c2_np"),
                ("c3_np", b1_t4["c3"], np_idxs, "c3_np"),
                ("ext", b2_t4, ext_idxs, "b2"),
                ("e180", b2_t4, e180_idxs, "b2"),
            ]:
                reranked = {}
                for qi in idxs:
                    sid_str = sim_id_map.get((stag, qi))
                    if sid_str and (lam_gl > 0 or lam_ice > 0):
                        reranked[qi] = rerank_items_within_formula(
                            ldict[qi],
                            [gl_out.get(sid_str, {}), ice_out.get(sid_str, {})],
                            [lam_gl, lam_ice],
                            gl_fuse,
                            top_n=top_n,
                        )
                    else:
                        reranked[qi] = ldict[qi]
                tag_res[name] = eval_lists(queries, reranked, idxs)["mrr25"]
            kname = f"top{top_n}_gl{lam_gl}_ice{lam_ice}"
            t5_sweep[kname] = tag_res
            print(f"  [Trial 5] {kname:22s} -> {tag_res}", flush=True)

    trials["trial5_simulators_glacier_iceberg"] = {
        "gl_meta": {k: gl_meta.get(k) for k in ("status", "n_mols_covered", "n_mols_scored", "n_scored", "seconds", "pred_per_s")},
        "ice_meta": {k: ice_meta.get(k) for k in ("status", "n_mols_covered", "n_mols_scored", "n_scored", "seconds", "pred_per_s")},
        "sweep": t5_sweep,
    }

    best_t5_key = max(
        t5_sweep.keys(),
        key=lambda k: t5_sweep[k]["c2_np"] + t5_sweep[k]["c3_np"] + t5_sweep[k]["ext"] + t5_sweep[k]["e180"],
    )
    print(f"  -> Best Trial 5: {best_t5_key} ({t5_sweep[best_t5_key]})", flush=True)

    # =========================================================================
    # TRIAL 6: Principled Z-Fusion vs 5-Fold OOF Ridge Meta-Reranker
    # =========================================================================
    print("\n=== TRIAL 6: Ensemble Calibration Check ===", flush=True)
    # Build 5-fold GroupKFold Ridge meta-reranker on B2 (ext + e180) over top-40 candidates
    parts_t5 = best_t5_key.split("_")
    best_topn = int(parts_t5[0][3:])
    best_lgl = float(parts_t5[1][2:])
    best_lice = float(parts_t5[2][3:])

    rows_meta_X, rows_meta_y, rows_meta_qi = [], [], []
    b2_all_idxs = ext_idxs + e180_idxs
    for qi in b2_all_idxs:
        items = b2_t4[qi][:40]
        if len(items) < 2:
            continue
        tk = queries[qi]["key"]
        sid_str = sim_id_map.get(("b2", qi))
        gl_m = gl_out.get(sid_str, {}) if sid_str else {}
        ice_m = ice_out.get(sid_str, {}) if sid_str else {}

        base_z = _z_arr([it["merged_rank_score"] for it in items])
        s2m_v = np.array([s2m_b2[qi].get(it["key"], np.nan) for it in items], dtype=np.float64)
        s2mr_v = np.array([s2mr_b2[qi].get(it["key"], np.nan) for it in items], dtype=np.float64)
        gl_v = np.array([gl_m.get(it["smiles"], np.nan) if gl_m.get(it["smiles"]) is not None else np.nan for it in items], dtype=np.float64)
        ice_v = np.array([ice_m.get(it["smiles"], np.nan) if ice_m.get(it["smiles"]) is not None else np.nan for it in items], dtype=np.float64)

        def _safe_z(v):
            ok = np.isfinite(v)
            z = np.zeros_like(v)
            if ok.sum() >= 2 and v[ok].std() > 1e-9:
                z[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
            return z

        X_q = np.stack(
            [
                base_z,
                _safe_z(s2m_v),
                _safe_z(s2mr_v),
                _safe_z(gl_v),
                _safe_z(ice_v),
                np.array([1.0 if it["source"] == "pubchem" else 0.0 for it in items]),
                np.array([1.0 if it["source"] == "gen" else 0.0 for it in items]),
            ],
            axis=1,
        )
        y_q = np.array([1.0 if it["key"] == tk else 0.0 for it in items], dtype=np.float64)
        rows_meta_X.append(X_q)
        rows_meta_y.append(y_q)
        rows_meta_qi.extend([qi] * len(items))

    X_m = np.concatenate(rows_meta_X, axis=0)
    y_m = np.concatenate(rows_meta_y, axis=0)
    q_m = np.asarray(rows_meta_qi, dtype=np.int64)
    uq = np.unique(q_m)
    rng_m = np.random.default_rng(42)
    fold_m = {int(u): int(f) for u, f in zip(uq, rng_m.integers(0, 5, len(uq)))}
    row_f = np.array([fold_m[int(u)] for u in q_m])
    oof_ridge = np.zeros(len(y_m), dtype=np.float64)
    for f in range(5):
        tr = row_f != f
        te = ~tr
        reg = Ridge(alpha=50.0).fit(X_m[tr], y_m[tr])
        oof_ridge[te] = reg.predict(X_m[te])

    ridge_lists = {}
    for qi in b2_all_idxs:
        m = q_m == qi
        if not m.any():
            ridge_lists[qi] = b2_t4[qi]
            continue
        sc = oof_ridge[m]
        top40 = [b2_t4[qi][i] for i in np.argsort(-sc, kind="stable")]
        ridge_lists[qi] = top40 + b2_t4[qi][40:]

    t6_res = {
        "principled_z_fusion": t5_sweep[best_t5_key],
        "oof_ridge_b2": {
            "ext": eval_lists(queries, ridge_lists, ext_idxs)["mrr25"],
            "e180": eval_lists(queries, ridge_lists, e180_idxs)["mrr25"],
        },
        "best_t4_tag": best_t4_tag,
        "best_t5_key": best_t5_key,
    }
    print("  [Trial 6 Comparison]", json.dumps(t6_res, indent=2), flush=True)
    trials["trial6_ensemble_calibration"] = t6_res

    with open(trials_path, "w") as f:
        json.dump(trials, f, indent=2)
    print(f"\nSaved Trials 4-6 to {trials_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
