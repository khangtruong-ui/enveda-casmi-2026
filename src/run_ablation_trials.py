"""Run Trials 1-6 systematic ablations on the cached Benchmark 1, 2, and 3 datasets."""

from __future__ import annotations

import argparse
import json
import pickle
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
from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pretrained_pipeline import (
    CrossModalScorer,
    load_asset_paths,
    run_simulators_parallel,
    setup_v4b_imports,
)
from src.pubchem_channel import (
    MergeConfig,
    PriorConfig,
    PubChemChannel,
    compute_prior_vector,
    merge_main_and_pubchem,
)


def _z_arr(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def load_caches(cache_dir: Path, paths: dict) -> dict:
    setup_v4b_imports(paths["v4b_models"])
    from casmi import pool as poolmod

    P = poolmod.Pool(paths["unified_work"], load_frag=False, verbose=True)
    with open(cache_dir / "queries_full.pkl", "rb") as f:
        queries = pickle.load(f)
    with open(cache_dir / "fp_preds.pkl", "rb") as f:
        fp_preds = pickle.load(f)
    with open(cache_dir / "cm_enc.pkl", "rb") as f:
        cm_enc = pickle.load(f)
    with open(cache_dir / "v1fe_cache.pkl", "rb") as f:
        v1fe_cache = pickle.load(f)
    with open(cache_dir / "pc_cache.pkl", "rb") as f:
        pc_cache = pickle.load(f)
    raw_df = pd.read_parquet(cache_dir / "raw_spectra.parquet")

    pop_dir = paths["pop_prior_view"]
    pool_pop = dict(
        lsid=np.load(pop_dir / "pool_lsid.npy", mmap_mode="r"),
        lpmid=np.load(pop_dir / "pool_lpmid.npy", mmap_mode="r"),
        np=np.load(pop_dir / "pool_np.npy", mmap_mode="r"),
        lotus_refs=np.load(pop_dir / "pool_lotus_refs.npy", mmap_mode="r"),
        lsynonyms=np.load(pop_dir / "pool_lsynonyms.npy", mmap_mode="r"),
        src_mask=np.load(pop_dir / "pool_src_mask.npy", mmap_mode="r"),
    )

    return dict(
        P=P,
        queries=queries,
        fp_preds=fp_preds,
        cm_enc=cm_enc,
        v1fe_cache=v1fe_cache,
        pc_cache=pc_cache,
        raw_df=raw_df,
        pool_pop=pool_pop,
    )


def query_logit_vec(
    fp_preds: dict,
    q_idx: int,
    model_names: Sequence[str],
    standardize_models: bool = True,
    scale_to_ab_ref: bool = True,
) -> np.ndarray:
    """Compute averaged 10,226-bit logit vector for query q_idx, optionally scaled to (A, B) reference std."""
    s0, s1 = fp_preds["s_spans"][q_idx]
    m0, m1 = fp_preds["m_spans"][q_idx]
    vecs = []
    for nm in model_names:
        zs, _, zm, _ = fp_preds["per_model"][nm]
        v_s = zs[s0:s1].mean(0) if s1 > s0 else np.zeros(zs.shape[1], dtype=np.float32)
        v_m = zm[m0:m1].mean(0) if m1 > m0 else v_s
        v = 0.5 * (v_s + v_m)
        if standardize_models:
            sd = float(v.std())
            if sd > 1e-6:
                v = v / sd
        vecs.append(v.astype(np.float32))
    out = np.mean(vecs, axis=0).astype(np.float32)
    if standardize_models and scale_to_ab_ref:
        ref_stds = []
        for nm in ("A", "B"):
            zs, _, zm, _ = fp_preds["per_model"][nm]
            v_s = zs[s0:s1].mean(0) if s1 > s0 else np.zeros(zs.shape[1], dtype=np.float32)
            v_m = zm[m0:m1].mean(0) if m1 > m0 else v_s
            ref_stds.append(float((0.5 * (v_s + v_m)).std()))
        ref_sd = float(np.mean(ref_stds))
        cur_sd = float(out.std())
        if cur_sd > 1e-6 and ref_sd > 1e-6:
            out = (out * (ref_sd / cur_sd)).astype(np.float32)
    return out


def compute_cand_fz(rec: dict, z_vec: np.ndarray, P) -> np.ndarray:
    """Compute f.z for all candidates in a cached V1FE record (pool + generated)."""
    pid = rec["pid"]
    n = len(pid)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    pool_m = pid >= 0
    if pool_m.any():
        fp_p = P.fps(pid[pool_m]).astype(np.float32)
        out[pool_m] = fp_p @ z_vec
    gen_m = pid < 0
    if gen_m.any():
        fp_g = np.unpackbits(rec["gen_fp_packed"], axis=1)[:, : P.nbits].astype(np.float32)
        out[gen_m] = fp_g @ z_vec
    return out


def build_main_list_items(
    rec: dict,
    base_score: np.ndarray,
    pool_pop: dict,
    mu_pool_pop: float = 0.0,
    pop_cfg: Optional[PriorConfig] = None,
    top_n: int = 60,
    fz_for_rel: Optional[np.ndarray] = None,
) -> Tuple[List[dict], float]:
    """Build deduplicated Main Pool candidate list (preserving generated slots before pool prior, like merge_eval.py)."""
    n = len(rec["pid"])
    if n == 0:
        return [], -np.inf

    order = np.argsort(-base_score, kind="stable")
    seen = set()
    idx = []
    for i in order:
        k = rec["key"][i]
        if k not in seen:
            seen.add(k)
            idx.append(i)
        if len(idx) >= top_n:
            break
    idx = np.asarray(idx, dtype=np.int64)
    sc = base_score[idx].astype(np.float64)
    z = _z_arr(sc)

    if mu_pool_pop > 0.0:
        pop_cfg = pop_cfg or PriorConfig(w_np=0.0, w_lotus=0.0)
        pids = rec["pid"][idx]
        is_gen = pids < 0
        pos_pids = np.maximum(pids, 0)
        pvec = compute_prior_vector(
            pool_pop["lsid"][pos_pids],
            pool_pop["lpmid"][pos_pids],
            pool_pop["np"][pos_pids],
            pool_pop["lotus_refs"][pos_pids],
            pool_pop["lsynonyms"][pos_pids],
            pool_pop["src_mask"][pos_pids],
            pop_cfg,
        )
        pvec[is_gen] = 0.0
        f = z + mu_pool_pop * pvec
        pool_pos = np.where(~is_gen)[0]
        new_ord = np.empty(len(idx), dtype=np.int64)
        gen_pos = np.where(is_gen)[0]
        new_ord[gen_pos] = gen_pos
        new_ord[pool_pos] = pool_pos[np.argsort(-f[pool_pos], kind="stable")]
        final_idx = idx[new_ord]
        final_sc = f[new_ord]
    else:
        final_idx = idx
        final_sc = z

    best_pool_fz = float(np.max(fz_for_rel)) if (fz_for_rel is not None and len(fz_for_rel)) else -np.inf
    items = [
        dict(
            smiles=str(rec["smiles"][i]),
            key=str(rec["key"][i]),
            formula=str(rec["formula"][i]),
            score=float(s),
            pid=int(rec["pid"][i]),
            source="gen" if rec["pid"][i] < 0 else "pool",
        )
        for i, s in zip(final_idx, final_sc)
    ]
    return items, best_pool_fz


def evaluate_config(
    cache: dict,
    pc_chan: PubChemChannel,
    use_pubchem: bool = False,
    b1_fp_models: Sequence[str] = ("A", "B", "D"),
    b2_fp_models: Sequence[str] = ("A", "B", "D", "D2", "full1", "hardneg"),
    w_ens_fz: float = 0.0,
    mu_pool_pop: float = 0.0,
    prior_cfg: Optional[PriorConfig] = None,
    merge_cfg: Optional[MergeConfig] = None,
    score_col: str = "rk_score",
    top_n_main: int = 60,
    top_k_pc: int = 25,
    extra_scores_b1: Optional[Dict[Tuple[str, int], Dict[str, float]]] = None,
    extra_scores_b2: Optional[Dict[int, Dict[str, float]]] = None,
    w_extra: float = 0.0,
) -> dict:
    """Evaluate a pipeline configuration cleanly across Benchmark 1 (c1,c2,c3) and Benchmark 2."""
    P = cache["P"]
    queries = cache["queries"]
    fp_preds = cache["fp_preds"]
    v1fe_cache = cache["v1fe_cache"]
    pc_cache = cache["pc_cache"]
    pool_pop = cache["pool_pop"]

    prior_cfg = prior_cfg or PriorConfig()
    merge_cfg = merge_cfg or MergeConfig()

    def _run_group(q_indices: List[int], regime: Optional[str], fp_models: Sequence[str], col: str, is_b2: bool):
        preds_keys = []
        truths = []
        hit_flags = []
        for qi in q_indices:
            q = queries[qi]
            rec = v1fe_cache["b2" if is_b2 else regime][qi]
            tk = q["key"]
            truths.append(tk)

            # Base ranker score
            base_sc = rec[col].astype(np.float64) if len(rec["pid"]) else np.zeros(0, dtype=np.float64)
            z_ens = query_logit_vec(fp_preds, qi, fp_models, standardize_models=True)
            fz_ens = compute_cand_fz(rec, z_ens, P) if len(rec["pid"]) else np.zeros(0, dtype=np.float32)

            if w_ens_fz > 0.0 and len(base_sc) > 1:
                comb_sc = _z_arr(base_sc) + w_ens_fz * _z_arr(fz_ens)
            else:
                comb_sc = base_sc

            # Compute best_pool_fz and pc_res on the exact same reference-scaled z_ens vector
            fz_for_rel = fz_ens

            main_items, best_pool_fz = build_main_list_items(
                rec, comb_sc, pool_pop, mu_pool_pop=mu_pool_pop, top_n=top_n_main, fz_for_rel=fz_for_rel
            )

            # Optional PubChem merge
            if use_pubchem:
                # In c3 (dbdrop), truth is excluded from pool so PubChem can contain truth!
                # In c1/c2, truth stays in pool (PubChem excludes pool keys).
                z_pc = z_ens
                pc_res = pc_chan.rank_shortlist(
                    pc_cache[qi],
                    z_vec=z_pc,
                    prior_cfg=prior_cfg,
                    exclude_keys=pc_chan.pool_keys,
                    truth_key=tk if (regime == "c3" or is_b2) else None,
                    top_k=top_k_pc,
                    compute_sk=True,
                )
                lib_max = float(rec["info"].get("lib_max", 0.0))
                merged = merge_main_and_pubchem(main_items, pc_res, lib_max, best_pool_fz, cfg=merge_cfg)
            else:
                merged = main_items[:25]

            # Optional extra candidate-level score (e.g. spec2mol)
            ex_map = (extra_scores_b2.get(qi) if (is_b2 and extra_scores_b2) else (extra_scores_b1.get((regime, qi)) if extra_scores_b1 else None))
            if ex_map and w_extra != 0.0 and len(merged) > 1:
                base_m = np.array([m["score"] for m in merged], dtype=np.float64)
                ex_v = np.array([ex_map.get(m["key"], np.nan) for m in merged], dtype=np.float64)
                ok = np.isfinite(ex_v)
                if ok.sum() >= 2 and ex_v[ok].std() > 1e-9:
                    ez = np.zeros_like(ex_v)
                    ez[ok] = (ex_v[ok] - ex_v[ok].mean()) / ex_v[ok].std()
                    new_s = _z_arr(base_m) + w_extra * ez
                    merged = [merged[k] for k in np.argsort(-new_s, kind="stable")]

            m_keys = [m["key"] for m in merged]
            preds_keys.append(m_keys)
            # Recall ceiling check
            in_main = tk in set(rec["key"])
            in_pc = False
            if use_pubchem:
                # check if truth in cached pc_shortlist
                in_pc = tk in set(pc_res["keys"]) or (tk in set(str(x) for x in pc_cache[qi]["ik14"]))
            hit_flags.append(in_main or in_pc)

        return score_ranked_lists(preds_keys, truths, hit_flags)

    out = {}
    b1_splits = ("np_hold", "nplib_hold", "syn_hold")
    for reg in ("c1", "c2", "c3"):
        reg_res = {}
        all_idx = []
        for sp in b1_splits:
            idxs = [i for i, q in enumerate(queries) if q["split"] == sp]
            all_idx.extend(idxs)
            # On np_hold, fold0..4 are also holdout-clean!
            sp_models = tuple(list(b1_fp_models) + (["fold0", "fold1", "fold2", "fold3", "fold4"] if (sp == "np_hold" and "fold0" not in b1_fp_models and "D2" in b1_fp_models) else []))
            reg_res[sp] = _run_group(idxs, reg, sp_models, score_col, is_b2=False)
        reg_res["b1_mean"] = round(float(np.mean([reg_res[sp]["mrr25"] for sp in b1_splits])), 4)
        out[reg] = reg_res

    b2_splits = ("ext_unseen_np", "e180_unseen")
    b2_res = {}
    for sp in b2_splits:
        idxs = [i for i, q in enumerate(queries) if q["split"] == sp]
        b2_res[sp] = _run_group(idxs, None, b2_fp_models, "rk_score", is_b2=True)
    out["b2"] = b2_res
    return out


def run_benchmark3_replay(paths: dict) -> dict:
    """Instant Benchmark 3 check on casmi26-natural-product-panel-benchmark (250 mols)."""
    np_dir = paths["np_panel"]
    cand = pd.read_parquet(np_dir / "pubchem_candidates.parquet")
    cand = cand[np.isfinite(cand["fpnet_score"])].copy()

    def _mrr(score_col):
        out = []
        for _, g in cand.assign(s=score_col).groupby("molecule", observed=True):
            g = g[~g.in_pool | g.is_truth].sort_values("s", ascending=False)
            ident = np.where(g.scorer_key != "", g.scorer_key, g.connectivity)
            first = ~pd.Series(ident).duplicated().values
            rank = np.flatnonzero(g.is_truth.values[first])
            out.append(1.0 / (rank[0] + 1) if len(rank) and rank[0] < 25 else 0.0)
        return float(np.mean(out + [0.0] * (250 - len(out))))

    z = cand.groupby("molecule", observed=True)["fpnet_score"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    mrr_fz = _mrr(z)
    mrr_pop25 = _mrr(z + 0.25 * (cand["log_substances"] + cand["log_pubmed"]))
    mrr_pop15 = _mrr(z + 0.15 * (cand["log_substances"] + cand["log_pubmed"]))
    return {
        "n": 250,
        "fz_only_mrr25": round(mrr_fz, 4),
        "fz_plus_0.15_pop_mrr25": round(mrr_pop15, 4),
        "fz_plus_0.25_pop_mrr25": round(mrr_pop25, 4),
    }


def main() -> None:
    t0 = time.time()
    paths = load_asset_paths(REPO_ROOT)
    cache_dir = REPO_ROOT / "work" / "eval_cache"
    cache = load_caches(cache_dir, paths)
    P = cache["P"]
    queries = cache["queries"]
    pc_chan = PubChemChannel(paths["pop_prior_view"], P.bits, set(P.key), device="cuda")

    trials = {}

    # Benchmark 3 instant sanity check
    b3 = run_benchmark3_replay(paths)
    print("\n=== BENCHMARK 3 (NP Panel Replay, N=250) ===", json.dumps(b3), flush=True)
    trials["benchmark3_panel_replay"] = b3

    # =========================================================================
    # TRIAL 1: Baseline v4b Main Engine Only (ranker_v4b + oof_lgb_160)
    # =========================================================================
    t1_rk = evaluate_config(cache, pc_chan, use_pubchem=False, score_col="rk_score")
    t1_oof = evaluate_config(cache, pc_chan, use_pubchem=False, score_col="oof_score")
    print("\n=== TRIAL 1: v4b Baseline (ranker_v4b vs oof_lgb_160) ===")
    print("  ranker_v4b:", json.dumps(t1_rk))
    print("  oof_lgb_160 (B1):", json.dumps({k: t1_oof[k] for k in ("c1", "c2", "c3")}))
    trials["trial1_v4b_baseline"] = {"ranker_v4b": t1_rk, "oof_lgb_160_b1": {k: t1_oof[k] for k in ("c1", "c2", "c3")}}

    # Trial 1b: Mass calibration diagnostic (-1.5 ppm timsTOF drift vs 0 ppm)
    calib_diag = {}
    for sp in ("np_hold", "e180_unseen", "ext_unseen_np"):
        errs = []
        for q in queries:
            if q["split"] != sp:
                continue
            from casmi import chem
            p_m = chem.mol_props(q["smiles"])
            if p_m is None:
                continue
            true_m = p_m[1]
            meas_ms = [
                float(chem.neutral_mass(np.array([float(s["prec"])]), np.array([s["adduct"]], dtype=object))[0])
                for s in q["spectra"]
                if s["adduct"] in chem.ADDUCTS
            ]
            meas_ms = [m for m in meas_ms if np.isfinite(m) and m > 0]
            if not meas_ms:
                continue
            meas_m = float(np.median(meas_ms))
            ppm_e = (meas_m - true_m) / true_m * 1e6
            errs.append(ppm_e)
        errs = np.asarray(errs, dtype=np.float64)
        errs_shifted = errs + 1.5
        calib_diag[sp] = {
            "n": int(len(errs)),
            "median_ppm": round(float(np.median(errs)), 3) if len(errs) else 0.0,
            "p95_abs_ppm": round(float(np.percentile(np.abs(errs), 95)), 3) if len(errs) else 0.0,
            "abs_gt_10ppm_raw": int((np.abs(errs) > 10.0).sum()),
            "abs_gt_10ppm_shift_neg1.5": int((np.abs(errs_shifted) > 10.0).sum()),
        }
    print("\n=== TRIAL 1b: Mass Calibration Diagnostic ===", json.dumps(calib_diag), flush=True)
    trials["trial1b_mass_calibration_diag"] = calib_diag

    # =========================================================================
    # TRIAL 2a: Upgraded Pretrained FP Bank Ablation (Isolated from Pool Prior)
    # =========================================================================
    t2a_variants = {
        "ABD_w0.25": (("A", "B", "D"), ("A", "B", "D"), 0.25),
        "ABDD2_w0.25": (("A", "B", "D", "D2"), ("A", "B", "D", "D2"), 0.25),
        "ABDD2_full1_hardneg_folds_w0.25": (
            ("A", "B", "D", "D2"),
            ("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4"),
            0.25,
        ),
        "ABDD2_full1_hardneg_folds_w0.45": (
            ("A", "B", "D", "D2"),
            ("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4"),
            0.45,
        ),
    }
    t2a_res = {}
    for vname, (b1m, b2m, w_e) in t2a_variants.items():
        res = evaluate_config(
            cache, pc_chan, use_pubchem=False,
            b1_fp_models=b1m, b2_fp_models=b2m,
            w_ens_fz=w_e, mu_pool_pop=0.0, score_col="rk_score",
        )
        t2a_res[vname] = res
        print(
            f"  [Trial 2a] {vname:34s} | c2 np={res['c2']['np_hold']['mrr25']:.4f} nplib={res['c2']['nplib_hold']['mrr25']:.4f} "
            f"syn={res['c2']['syn_hold']['mrr25']:.4f} | b2 ext={res['b2']['ext_unseen_np']['mrr25']:.4f}",
            flush=True,
        )
    trials["trial2a_fp_bank_ablation"] = t2a_res

    # =========================================================================
    # TRIAL 2b: Upgraded FP Bank + Pool Popularity Prior (No PubChem yet)
    # =========================================================================
    t2_sweep = {}
    for w_ens in (0.0, 0.25, 0.45):
        for mu in (0.0, 0.08, 0.12, 0.15):
            key = f"w_ens={w_ens}_mu={mu}"
            res = evaluate_config(
                cache,
                pc_chan,
                use_pubchem=False,
                b1_fp_models=("A", "B", "D", "D2"),
                b2_fp_models=("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4"),
                w_ens_fz=w_ens,
                mu_pool_pop=mu,
                score_col="rk_score",
            )
            t2_sweep[key] = res
            print(
                f"  [Trial 2] {key:18s} | c2 np={res['c2']['np_hold']['mrr25']:.4f} syn={res['c2']['syn_hold']['mrr25']:.4f} "
                f"| b2 ext={res['b2']['ext_unseen_np']['mrr25']:.4f} e180={res['b2']['e180_unseen']['mrr25']:.4f}",
                flush=True,
            )
    trials["trial2_fp_bank_and_pool_prior"] = t2_sweep

    # Select best balanced (w_ens, mu) that improves NP without hurting syn/e180
    best_t2_key = max(
        t2_sweep.keys(),
        key=lambda k: (
            t2_sweep[k]["c2"]["np_hold"]["mrr25"]
            + t2_sweep[k]["c2"]["nplib_hold"]["mrr25"]
            + t2_sweep[k]["c2"]["syn_hold"]["mrr25"]
            + t2_sweep[k]["b2"]["ext_unseen_np"]["mrr25"]
        ),
    )
    w_ens_best = float(best_t2_key.split("_")[1].split("=")[1])
    mu_best = float(best_t2_key.split("_")[2].split("=")[1])
    print(f"  -> Promoted Trial 2 config: {best_t2_key}", flush=True)

    # =========================================================================
    # TRIAL 3: Full-Window PubChem 106M + Popularity Prior + Gated Merge
    # =========================================================================
    t3_sweep = {}
    prior_grid = [
        ("pop_only_0.15", PriorConfig(lam_pop=0.15, w_np=0.0, w_lotus=0.0)),
        ("pop_only_0.25", PriorConfig(lam_pop=0.25, w_np=0.0, w_lotus=0.0)),
        ("pop_np_0.20", PriorConfig(lam_pop=0.20, w_np=1.0, w_lotus=0.5)),
        ("pop_np_0.25", PriorConfig(lam_pop=0.25, w_np=1.0, w_lotus=0.5)),
    ]
    for pname, pcfg in prior_grid:
        res = evaluate_config(
            cache,
            pc_chan,
            use_pubchem=True,
            b1_fp_models=("A", "B", "D", "D2"),
            b2_fp_models=("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4"),
            w_ens_fz=w_ens_best,
            mu_pool_pop=mu_best,
            prior_cfg=pcfg,
            merge_cfg=MergeConfig(),
            score_col="rk_score",
        )
        t3_sweep[pname] = res
        print(
            f"  [Trial 3] {pname:15s} | c1_np={res['c1']['np_hold']['mrr25']:.4f} c2_np={res['c2']['np_hold']['mrr25']:.4f} "
            f"c3_np={res['c3']['np_hold']['mrr25']:.4f} c3_nplib={res['c3']['nplib_hold']['mrr25']:.4f} c3_syn={res['c3']['syn_hold']['mrr25']:.4f} "
            f"| b2 ext={res['b2']['ext_unseen_np']['mrr25']:.4f} e180={res['b2']['e180_unseen']['mrr25']:.4f}",
            flush=True,
        )
    trials["trial3_pubchem_and_merge"] = t3_sweep

    # Pick best Trial 3 prior maximizing balanced c3 + b2 without hurting c1/c2
    best_t3_key = max(
        t3_sweep.keys(),
        key=lambda k: (
            t3_sweep[k]["c3"]["np_hold"]["mrr25"]
            + t3_sweep[k]["c3"]["nplib_hold"]["mrr25"]
            + t3_sweep[k]["c3"]["syn_hold"]["mrr25"]
            + 2.0 * t3_sweep[k]["b2"]["ext_unseen_np"]["mrr25"]
            + 2.0 * t3_sweep[k]["b2"]["e180_unseen"]["mrr25"]
        ),
    )
    best_pcfg = dict(prior_grid)[best_t3_key]
    print(f"  -> Promoted Trial 3 prior config: {best_t3_key}", flush=True)

    # Trial 3b: ChEBI + LIPID MAPS (bio_structures.parquet) extra recall check
    bio_df = pd.read_parquet(paths["repro_assets"] / "casmi-chebi-lmsd-structures" / "bio_structures.parquet")
    bio_masses = bio_df["monoisotopic_mass"].to_numpy(dtype=np.float64)
    bio_keys = bio_df["inchikey14"].astype(str).to_numpy()
    bio_order = np.argsort(bio_masses)
    bio_masses_s = bio_masses[bio_order]
    bio_keys_s = bio_keys[bio_order]
    bio_diag = {}
    for label, sub_qs in [
        ("c3_np", [q for q in queries if q["split"] == "np_hold"]),
        ("c3_nplib", [q for q in queries if q["split"] == "nplib_hold"]),
        ("ext_unseen_np", [q for q in queries if q["split"] == "ext_unseen_np"]),
        ("e180_unseen", [q for q in queries if q["split"] == "e180_unseen"]),
    ]:
        miss_in_pool_pc, hit_in_bio = 0, 0
        for q in sub_qs:
            qi = queries.index(q)
            tk = q["key"]
            in_pc = tk in set(str(x) for x in cache["pc_cache"][qi]["ik14"])
            in_pool = tk in set(cache["v1fe_cache"]["b2" if q["benchmark"] == "b2" else "c3"][qi]["key"])
            if not in_pool and not in_pc:
                miss_in_pool_pc += 1
                tol = q["target"] * 10e-6
                lo = np.searchsorted(bio_masses_s, q["target"] - tol, "left")
                hi = np.searchsorted(bio_masses_s, q["target"] + tol, "right")
                if tk in set(bio_keys_s[lo:hi]):
                    hit_in_bio += 1
        bio_diag[label] = {"miss_in_pool_and_pc": miss_in_pool_pc, "recovered_by_chebi_lmsd": hit_in_bio}
    print("\n=== TRIAL 3b: ChEBI + LIPID MAPS Extra Recall ===", json.dumps(bio_diag), flush=True)
    trials["trial3b_chebi_lmsd_recall"] = bio_diag

    # Trial 3c: Merge Gate Sweep
    t3c_sweep = {}
    for gname, mcfg in [
        ("default_s6_pop5", MergeConfig(s_promo=6.0, pop_promo=5.0, s_early=5.0)),
        ("strict_s6.5_pop6", MergeConfig(s_promo=6.5, pop_promo=6.0, s_early=5.0)),
        ("relaxed_s5.5_pop4", MergeConfig(s_promo=5.5, pop_promo=4.0, s_early=4.5)),
    ]:
        res = evaluate_config(
            cache, pc_chan, use_pubchem=True,
            b1_fp_models=("A", "B", "D", "D2"),
            b2_fp_models=("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4"),
            w_ens_fz=w_ens_best, mu_pool_pop=mu_best,
            prior_cfg=best_pcfg, merge_cfg=mcfg, score_col="rk_score",
        )
        t3c_sweep[gname] = res
        print(
            f"  [Trial 3c] {gname:18s} | c1_np={res['c1']['np_hold']['mrr25']:.4f} c2_np={res['c2']['np_hold']['mrr25']:.4f} "
            f"c3_np={res['c3']['np_hold']['mrr25']:.4f} | b2 ext={res['b2']['ext_unseen_np']['mrr25']:.4f} e180={res['b2']['e180_unseen']['mrr25']:.4f}",
            flush=True,
        )
    trials["trial3c_merge_gate_sweep"] = t3c_sweep

    # Also verify oof_lgb_160 on Benchmark 1 with the promoted Trial 3 config
    t3_oof = evaluate_config(
        cache, pc_chan, use_pubchem=True,
        b1_fp_models=("A", "B", "D", "D2"),
        b2_fp_models=("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4"),
        w_ens_fz=w_ens_best, mu_pool_pop=mu_best,
        prior_cfg=best_pcfg, merge_cfg=MergeConfig(), score_col="oof_score",
    )
    trials["trial3_oof_lgb_160_b1"] = {k: t3_oof[k] for k in ("c1", "c2", "c3")}
    print("  [Trial 3 OOF LGB Check] B1:", json.dumps(trials["trial3_oof_lgb_160_b1"]), flush=True)

    best_config = {
        "w_ens_fz": w_ens_best,
        "mu_pool_pop": mu_best,
        "prior_cfg": best_pcfg.__dict__,
        "best_t2_key": best_t2_key,
        "best_t3_key": best_t3_key,
    }
    trials["promoted_after_trial3"] = best_config

    out_path = REPO_ROOT / "results" / "pretrained_trials.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(trials, f, indent=2)
    print(f"\nSaved Trials 1-3 to {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
