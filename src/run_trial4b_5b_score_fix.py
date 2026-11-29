"""Trial 4b & 5b: Continuous slot-interpolated score preservation, lib_max gating,
spec2mol + GLACIER combination, and sharded 2-GPU ICEBERG pilot on ext_unseen_np (N=69).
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_pretrained_pipeline import score_ranked_lists
from src.gpu_monitor import GPUMonitor
from src.pretrained_pipeline import (
    CrossModalScorer,
    _load_py_module,
    load_asset_paths,
    run_iceberg_sharded,
)
from src.pubchem_channel import MergeConfig, PriorConfig, PubChemChannel, merge_main_and_pubchem
from src.run_ablation_trials import (
    _z_arr,
    build_main_list_items,
    compute_cand_fz,
    load_caches,
    query_logit_vec,
)


def assign_monotone_continuous_scores(merged: List[dict]) -> List[float]:
    """Preserve real continuous main-pool score gaps while placing PubChem items monotonically at their merged slots."""
    n = len(merged)
    if n == 0:
        return []
    main_pos = [i for i, it in enumerate(merged) if it["source"] != "pubchem"]
    if not main_pos:
        return [float(it["score"]) for it in merged]

    # Enforce monotonically non-increasing scores on main items (respecting merged order)
    m_vals = np.array([float(merged[i]["score"]) for i in main_pos], dtype=np.float64)
    for k in range(len(m_vals) - 2, -1, -1):
        if m_vals[k] < m_vals[k + 1] + 1e-4:
            m_vals[k] = m_vals[k + 1] + 1e-4

    out = np.empty(n, dtype=np.float64)
    for k, i in enumerate(main_pos):
        out[i] = m_vals[k]

    # Typical adjacent step for head/tail PubChem extrapolation
    step = float(np.median(np.maximum(np.diff(-m_vals), 0.05))) if len(m_vals) > 1 else 0.25
    step = max(min(step, 0.5), 0.1)

    # Leading PubChem items (before first main item)
    first_m = main_pos[0]
    if first_m > 0:
        for i in range(first_m):
            out[i] = out[first_m] + (first_m - i) * step

    # Between consecutive main anchors
    for k in range(len(main_pos) - 1):
        a, b = main_pos[k], main_pos[k + 1]
        if b - a > 1:
            va, vb = out[a], out[b]
            cnt = b - a
            for off in range(1, cnt):
                out[a + off] = va - (va - vb) * (off / float(cnt))

    # Trailing PubChem items (after last main item)
    last_m = main_pos[-1]
    if last_m < n - 1:
        for off in range(1, n - last_m):
            out[last_m + off] = out[last_m] - off * step

    return out.tolist()


def eval_lists(queries: List[dict], lists_by_qi: Dict[int, List[dict]], idxs: List[int]) -> dict:
    preds = [[it["key"] for it in lists_by_qi[qi]] for qi in idxs]
    truths = [queries[qi]["key"] for qi in idxs]
    return score_ranked_lists(preds, truths)


def rerank_whole_with_scores(
    items: List[dict], base_scores: Sequence[float], score_map: Dict[str, float], w: float
) -> Tuple[List[dict], List[float]]:
    if len(items) < 2 or not score_map or w == 0.0:
        return items, list(base_scores)
    base = np.asarray(base_scores, dtype=np.float64)
    vals = np.array([score_map.get(it["key"], np.nan) for it in items], dtype=np.float64)
    ok = np.isfinite(vals)
    if ok.sum() < 2 or vals[ok].std() <= 1e-9:
        return items, list(base_scores)
    vz = np.zeros_like(vals)
    vz[ok] = (vals[ok] - vals[ok].mean()) / vals[ok].std()
    comb = _z_arr(base) + w * vz
    order = np.argsort(-comb, kind="stable")
    return [items[i] for i in order], [float(comb[i]) for i in order]


def main() -> None:
    t0 = time.time()
    paths = load_asset_paths(REPO_ROOT)
    cache_dir = REPO_ROOT / "work" / "eval_cache"
    trials_path = REPO_ROOT / "results" / "pretrained_trials.json"
    trials = json.loads(trials_path.read_text())

    cache = load_caches(cache_dir, paths)
    P = cache["P"]
    queries = cache["queries"]
    cm_enc = cache["cm_enc"]
    raw_df = cache["raw_df"]
    pc_chan = PubChemChannel(paths["pop_prior_view"], P.bits, set(P.key), device="cuda")

    pcfg = PriorConfig(lam_pop=0.25, w_lsid=1.0, w_lpmid=1.0, w_np=1.0, w_lotus=0.5)
    mcfg = MergeConfig(s_promo=5.5, pop_promo=4.0, s_early=4.5, max_k=45)

    np_idxs = [i for i, q in enumerate(queries) if q["split"] == "np_hold"]
    ext_idxs = [i for i, q in enumerate(queries) if q["split"] == "ext_unseen_np"]
    e180_idxs = [i for i, q in enumerate(queries) if q["split"] == "e180_unseen"]
    target_b2 = ext_idxs + e180_idxs

    def _build(qi: int, regime: Optional[str], fp_models: Sequence[str], is_b2: bool):
        q = queries[qi]
        rec = cache["v1fe_cache"]["b2" if is_b2 else regime][qi]
        base_sc = rec["rk_score"].astype(np.float64) if len(rec["pid"]) else np.zeros(0, dtype=np.float64)
        z_ens = query_logit_vec(cache["fp_preds"], qi, fp_models, standardize_models=True)
        fz_ens = compute_cand_fz(rec, z_ens, P) if len(rec["pid"]) else np.zeros(0, dtype=np.float32)
        main_items, best_fz = build_main_list_items(
            rec, base_sc, cache["pool_pop"], mu_pool_pop=0.15, top_n=45, fz_for_rel=fz_ens
        )
        lib_max = float(rec["info"].get("lib_max", 0.0))
        if lib_max >= mcfg.lib_tau:
            pc_res = dict(smiles=[], keys=[], formulas=[], scores=[], fz_top=None, top_sc=None, top_pop=0.0, n_win=0)
        else:
            pc_res = pc_chan.rank_shortlist(
                cache["pc_cache"][qi],
                z_vec=z_ens,
                prior_cfg=pcfg,
                exclude_keys=pc_chan.pool_keys,
                truth_key=q["key"] if (regime == "c3" or is_b2) else None,
                top_k=45,
                compute_sk=True,
            )
        merged = merge_main_and_pubchem(main_items, pc_res, lib_max, best_fz, cfg=mcfg)
        cont_scores = assign_monotone_continuous_scores(merged)
        raw_scores = [float(it["score"]) for it in merged]
        return dict(items=merged, cont_scores=cont_scores, raw_scores=raw_scores, lib_max=lib_max)

    print("[Step 1] Building promoted Trial 3c top-45 lists for c2_np, c3_np, b2...", flush=True)
    b1_c2 = {qi: _build(qi, "c2", ("A", "B", "D", "D2", "fold0", "fold1", "fold2", "fold3", "fold4"), False) for qi in np_idxs}
    b1_c3 = {qi: _build(qi, "c3", ("A", "B", "D", "D2", "fold0", "fold1", "fold2", "fold3", "fold4"), False) for qi in np_idxs}
    b2_d = {
        qi: _build(qi, None, ("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4"), True)
        for qi in target_b2
    }
    print(f"  Built 459 lists in {time.time() - t0:.1f}s", flush=True)

    gl_fuse = _load_py_module("gl_fuse", paths["repro_assets"] / "casmi26-glacier" / "gl_fuse.py")
    ice_fuse = _load_py_module("ice_fuse", paths["repro_assets"] / "casmi26-iceberg" / "fuse.py")
    gl_out = json.loads((REPO_ROOT / "work" / "trial5_sim" / "gl_work" / "gl_out.json").read_text())

    # Score spec2mol + spec2mol-r on the 459 lists
    print("[Step 2] Scoring spec2mol + spec2mol-r...", flush=True)
    cms = CrossModalScorer(paths["repro_assets"], use_spec2mol=True, use_spec2mol_r=True, device="cuda:0")
    s2m_c2 = {}
    s2m_c3 = {}
    for qi in np_idxs:
        for d_src, d_out in [(b1_c2[qi], s2m_c2), (b1_c3[qi], s2m_c3)]:
            its = d_src["items"]
            sc = cms.score_candidates_full(cm_enc["full"][qi], [it["smiles"] for it in its], P, [it.get("pid", -1) for it in its])
            d_out[qi] = {it["key"]: float(v) for it, v in zip(its, sc) if np.isfinite(v)}
    s2m_b2, s2mr_b2 = {}, {}
    for qi in target_b2:
        its = b2_d[qi]["items"]
        smis = [it["smiles"] for it in its]
        pids = [it.get("pid", -1) for it in its]
        sc_f = cms.score_candidates_full(cm_enc["full"][qi], smis, P, pids)
        sc_r = cms.score_candidates_r(cm_enc["r"][qi], smis)
        s2m_b2[qi] = {it["key"]: float(v) for it, v in zip(its, sc_f) if np.isfinite(v)}
        s2mr_b2[qi] = {it["key"]: float(v) for it, v in zip(its, sc_r) if np.isfinite(v)}
    del cms
    torch.cuda.empty_cache()

    results: Dict[str, dict] = {}
    base_metrics = {
        "c2_np": eval_lists(queries, {qi: b1_c2[qi]["items"] for qi in np_idxs}, np_idxs)["mrr25"],
        "c3_np": eval_lists(queries, {qi: b1_c3[qi]["items"] for qi in np_idxs}, np_idxs)["mrr25"],
        "ext": eval_lists(queries, {qi: b2_d[qi]["items"] for qi in ext_idxs}, ext_idxs)["mrr25"],
        "e180": eval_lists(queries, {qi: b2_d[qi]["items"] for qi in e180_idxs}, e180_idxs)["mrr25"],
    }
    results["trial3c_base"] = base_metrics
    print("  [Base T3c]", base_metrics, flush=True)

    # Trial 4b: Continuous slot-interpolated spec2mol / spec2mol-r
    t4b = {}
    for mode in ("whole", "within_formula"):
        for w_f, w_r in [(0.15, 0.0), (0.25, 0.0), (0.35, 0.0), (0.0, 0.25), (0.15, 0.15)]:
            tag = f"{mode}_f{w_f}_r{w_r}"
            if mode == "whole":
                c2_its = {qi: rerank_whole_with_scores(b1_c2[qi]["items"], b1_c2[qi]["cont_scores"], s2m_c2[qi], w_f)[0] for qi in np_idxs}
                c3_its = {qi: rerank_whole_with_scores(b1_c3[qi]["items"], b1_c3[qi]["cont_scores"], s2m_c3[qi], w_f)[0] for qi in np_idxs}
                ext_its = {}
                e180_its = {}
                for idxs, out_d in [(ext_idxs, ext_its), (e180_idxs, e180_its)]:
                    for qi in idxs:
                        its1, sc1 = rerank_whole_with_scores(b2_d[qi]["items"], b2_d[qi]["cont_scores"], s2m_b2[qi], w_f)
                        its2, _ = rerank_whole_with_scores(its1, sc1, s2mr_b2[qi], w_r)
                        out_d[qi] = its2
            else:
                def _wf(its, sc, smaps, lams):
                    if len(its) < 2:
                        return its
                    ord_i = gl_fuse.rerank_multi([x["smiles"] for x in its], [x["key"] for x in its], sc, [x["formula"] for x in its], smaps, lams, top_n=45)
                    return [its[i] for i in ord_i]
                c2_its = {qi: _wf(b1_c2[qi]["items"], b1_c2[qi]["cont_scores"], [s2m_c2[qi]], [w_f]) for qi in np_idxs}
                c3_its = {qi: _wf(b1_c3[qi]["items"], b1_c3[qi]["cont_scores"], [s2m_c3[qi]], [w_f]) for qi in np_idxs}
                ext_its = {qi: _wf(b2_d[qi]["items"], b2_d[qi]["cont_scores"], [s2m_b2[qi], s2mr_b2[qi]], [w_f, w_r]) for qi in ext_idxs}
                e180_its = {qi: _wf(b2_d[qi]["items"], b2_d[qi]["cont_scores"], [s2m_b2[qi], s2mr_b2[qi]], [w_f, w_r]) for qi in e180_idxs}
            row = {
                "c2_np": eval_lists(queries, c2_its, np_idxs)["mrr25"],
                "c3_np": eval_lists(queries, c3_its, np_idxs)["mrr25"],
                "ext": eval_lists(queries, ext_its, ext_idxs)["mrr25"],
                "e180": eval_lists(queries, e180_its, e180_idxs)["mrr25"],
            }
            t4b[tag] = row
            print(f"  [Trial 4b cont] {tag:25s} -> {row}", flush=True)
    results["trial4b_spec2mol_cont"] = t4b

    # Trial 5b: GLACIER with cont_scores vs raw_scores + lib_gate + optional spec2mol-r
    t5b_gl = {}
    for score_kind in ("cont_scores", "raw_scores"):
        for use_gate in (False, True):
            for topn, lgl in [(30, 0.35), (30, 0.50), (40, 0.50), (40, 0.65)]:
                res_row = {}
                for name, src_d, idxs, stag in [
                    ("c2_np", b1_c2, np_idxs, "c2_np"),
                    ("c3_np", b1_c3, np_idxs, "c3_np"),
                    ("ext", b2_d, ext_idxs, "b2"),
                    ("e180", b2_d, e180_idxs, "b2"),
                ]:
                    reranked = {}
                    for qi in idxs:
                        its = src_d[qi]["items"]
                        if len(its) < 2 or (use_gate and src_d[qi]["lib_max"] >= 0.90):
                            reranked[qi] = its
                            continue
                        sid = f"{stag}__{queries[qi]['mid']}"
                        ord_i = gl_fuse.rerank_multi(
                            [x["smiles"] for x in its],
                            [x["key"] for x in its],
                            src_d[qi][score_kind],
                            [x["formula"] for x in its],
                            [gl_out.get(sid, {})],
                            [lgl],
                            top_n=topn,
                        )
                        reranked[qi] = [its[i] for i in ord_i]
                    res_row[name] = eval_lists(queries, reranked, idxs)["mrr25"]
                k = f"{score_kind}_gate{int(use_gate)}_top{topn}_gl{lgl}"
                t5b_gl[k] = res_row
                print(f"  [Trial 5b GL] {k:34s} -> {res_row}", flush=True)
    results["trial5b_glacier_cont"] = t5b_gl

    # Trial 5b combo: best Trial 4b whole + GLACIER
    t5b_combo = {}
    for w_f, w_r in [(0.15, 0.0), (0.0, 0.25), (0.15, 0.15)]:
        for topn, lgl in [(30, 0.35), (40, 0.50), (40, 0.65)]:
            res_row = {}
            for name, src_d, s2m_map, s2mr_map, idxs, stag in [
                ("c2_np", b1_c2, s2m_c2, None, np_idxs, "c2_np"),
                ("c3_np", b1_c3, s2m_c3, None, np_idxs, "c3_np"),
                ("ext", b2_d, s2m_b2, s2mr_b2, ext_idxs, "b2"),
                ("e180", b2_d, s2m_b2, s2mr_b2, e180_idxs, "b2"),
            ]:
                reranked = {}
                for qi in idxs:
                    its, sc = rerank_whole_with_scores(src_d[qi]["items"], src_d[qi]["cont_scores"], s2m_map[qi], w_f)
                    if s2mr_map is not None and w_r > 0:
                        its, sc = rerank_whole_with_scores(its, sc, s2mr_map[qi], w_r)
                    sid = f"{stag}__{queries[qi]['mid']}"
                    if len(its) >= 2 and src_d[qi]["lib_max"] < 0.90:
                        ord_i = gl_fuse.rerank_multi(
                            [x["smiles"] for x in its],
                            [x["key"] for x in its],
                            sc,
                            [x["formula"] for x in its],
                            [gl_out.get(sid, {})],
                            [lgl],
                            top_n=topn,
                        )
                        its = [its[i] for i in ord_i]
                    reranked[qi] = its
                res_row[name] = eval_lists(queries, reranked, idxs)["mrr25"]
            k = f"f{w_f}_r{w_r}_top{topn}_gl{lgl}"
            t5b_combo[k] = res_row
            print(f"  [Trial 5b Combo] {k:28s} -> {res_row}", flush=True)
    results["trial5b_spec2mol_plus_glacier"] = t5b_combo

    # Trial 5b non-GLACIER spec2mol fallback check (apply spec2mol w_f=0.15 only when GLACIER has no predictions)
    non_gl_fallback = {}
    for topn in (30, 40):
        res_row = {}
        for name, src_d, s2m_map, idxs, stag in [
            ("c2_np", b1_c2, s2m_c2, np_idxs, "c2_np"),
            ("c3_np", b1_c3, s2m_c3, np_idxs, "c3_np"),
            ("ext", b2_d, s2m_b2, ext_idxs, "b2"),
            ("e180", b2_d, s2m_b2, e180_idxs, "b2"),
        ]:
            reranked = {}
            for qi in idxs:
                its = src_d[qi]["items"]
                sid = f"{stag}__{queries[qi]['mid']}"
                gl_scores = gl_out.get(sid, {})
                has_gl = any(gl_scores.get(x["smiles"]) is not None for x in its[:topn])
                if has_gl and len(its) >= 2:
                    ord_i = gl_fuse.rerank_multi(
                        [x["smiles"] for x in its],
                        [x["key"] for x in its],
                        src_d[qi]["raw_scores"],
                        [x["formula"] for x in its],
                        [gl_scores],
                        [0.50],
                        top_n=topn,
                    )
                    reranked[qi] = [its[i] for i in ord_i]
                elif len(its) >= 2:
                    reranked[qi], _ = rerank_whole_with_scores(its, src_d[qi]["raw_scores"], s2m_map[qi], 0.15)
                else:
                    reranked[qi] = its
            res_row[name] = eval_lists(queries, reranked, idxs)["mrr25"]
        k = f"gl0.50_nongl_s2m0.15_top{topn}"
        non_gl_fallback[k] = res_row
        print(f"  [Trial 5b Non-GL fallback] {k:28s} -> {res_row}", flush=True)
    results["trial5b_non_gl_spec2mol_fallback"] = non_gl_fallback

    # Trial 5b sharded 2-GPU ICEBERG pilot on ext_unseen_np (N=69)
    print("\n[Step 3] Running sharded 2-GPU ICEBERG pilot on ext_unseen_np (N=69)...", flush=True)
    ice_cands = {}
    ice_rows = []
    ext_mid_by_qi = {}
    for qi in ext_idxs:
        q = queries[qi]
        its = b2_d[qi]["items"]
        c_smis = ice_fuse.ice_candidates([x["smiles"] for x in its], [x["formula"] for x in its], top_n=40)
        if not c_smis:
            continue
        if not any(s["mode"] > 0 and s["adduct"] in ("[M+H]+", "[M+Na]+") for s in q["spectra"]):
            continue
        mid = str(q["mid"])
        ext_mid_by_qi[qi] = mid
        ice_cands[mid] = c_smis
        ice_rows.append(raw_df[raw_df["molecule_id"] == q["mid"]])

    ice_df = pd.concat(ice_rows, ignore_index=True) if ice_rows else raw_df.iloc[:0]
    gpu_ice_log = REPO_ROOT / "work" / "logs" / "gpu_trial5b_iceberg_ext.csv"
    t_ice0 = time.time()
    with GPUMonitor(gpu_ice_log, interval_sec=2):
        ice_out, ice_metas = run_iceberg_sharded(
            paths["repro_assets"],
            ice_df,
            ice_cands,
            REPO_ROOT / "work" / "trial5b_ice_ext",
            budget_per_gpu_s=300.0,
            use_site="none",
            any_rdkit=True,
        )
    ice_dt = time.time() - t_ice0
    print("  ICEBERG sharded metas:", ice_metas, f"wall={ice_dt:.1f}s", flush=True)

    ice_ablation = {}
    for sc_kind in ("raw_scores", "cont_scores"):
        for topn in (30, 40):
            for lgl, lice in [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (0.65, 0.0), (0.65, 0.35), (0.35, 0.35)]:
                preds = []
                for qi in ext_idxs:
                    its = b2_d[qi]["items"]
                    if len(its) >= 2 and (lgl > 0 or lice > 0):
                        sid_gl = f"b2__{queries[qi]['mid']}"
                        sid_ice = str(queries[qi]["mid"])
                        ord_i = gl_fuse.rerank_multi(
                            [x["smiles"] for x in its],
                            [x["key"] for x in its],
                            b2_d[qi][sc_kind],
                            [x["formula"] for x in its],
                            [gl_out.get(sid_gl, {}), ice_out.get(sid_ice, {})],
                            [lgl, lice],
                            top_n=topn,
                        )
                        its = [its[i] for i in ord_i]
                    preds.append([x["key"] for x in its])
                m = score_ranked_lists(preds, [queries[qi]["key"] for qi in ext_idxs])
                k = f"{sc_kind}_top{topn}_gl{lgl}_ice{lice}"
                ice_ablation[k] = m["mrr25"]
                print(f"  [Trial 5b ICE ext] {k:34s} -> ext_mrr25={m['mrr25']:.4f} (r1={m['r1']:.4f}, r5={m['r5']:.4f})", flush=True)

    results["trial5b_iceberg_sharded_ext_pilot"] = {
        "n_covered_queries": len(ice_cands),
        "wall_seconds": round(ice_dt, 2),
        "metas": ice_metas,
        "ext_mrr25_sweep": ice_ablation,
    }

    trials["trial4b_5b_continuous_score_and_gate"] = results
    trials_path.write_text(json.dumps(trials, indent=2))
    print(f"\nSaved Trial 4b/5b results to {trials_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
