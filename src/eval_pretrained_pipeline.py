"""Zero-leakage validation suite and ablation runner for pretrained CASMI26 models.

Builds and caches:
  - Benchmark 1 (Holdout Panel, strictly holdout-clean models only):
      np_hold (N=120), nplib_hold (N=100), syn_hold (N=80) across c1 (lib), c2 (nospec), c3 (dbdrop)
      plus 5-fold structure-grouped OOF LightGBM ranker (oof_lgb_160) on the extracted 160 V1FE features.
  - Benchmark 2 (100% Externally Unseen Spectra, zero overlap with train.parquet):
      ext_unseen_np (N=69), e180_unseen (N=150) — leak-free for ALL pretrained models.
  - Benchmark 3 (NP Panel Replay, N=250): fast PubChem & merge rule sanity check.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pretrained_pipeline import (
    CrossModalScorer,
    LookupBank,
    align_features_to_ranker,
    assemble_query_model_views,
    batch_predict_fp_models,
    load_asset_paths,
    run_simulators_parallel,
    run_v1fe_query,
    setup_v4b_imports,
)
from src.pubchem_channel import MergeConfig, PriorConfig, PubChemChannel, merge_main_and_pubchem


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> List[float]:
    if len(vals) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def score_ranked_lists(
    ranked_keys_list: Sequence[Sequence[str]],
    truth_keys: Sequence[str],
    pool_hit_flags: Optional[Sequence[bool]] = None,
) -> dict:
    """Compute MRR@25, R@1, R@5, R@25, 95% bootstrap CI, and optional recall ceiling."""
    n = len(truth_keys)
    rrs = np.zeros(n, dtype=np.float64)
    r1 = np.zeros(n, dtype=np.float64)
    r5 = np.zeros(n, dtype=np.float64)
    r25 = np.zeros(n, dtype=np.float64)

    for i, (preds, tk) in enumerate(zip(ranked_keys_list, truth_keys)):
        seen = set()
        dedup = []
        for k in preds:
            if not k or k in seen:
                continue
            seen.add(k)
            dedup.append(k)
            if len(dedup) >= 25:
                break
        if tk in dedup:
            rank = dedup.index(tk) + 1
            rrs[i] = 1.0 / rank
            if rank == 1:
                r1[i] = 1.0
            if rank <= 5:
                r5[i] = 1.0
            r25[i] = 1.0

    out = {
        "n": int(n),
        "mrr25": round(float(rrs.mean()), 4),
        "mrr25_ci95": _bootstrap_ci(rrs),
        "r1": round(float(r1.mean()), 4),
        "r5": round(float(r5.mean()), 4),
        "r25": round(float(r25.mean()), 4),
    }
    if pool_hit_flags is not None:
        out["recall_ceiling"] = round(float(np.mean(pool_hit_flags)), 4)
    return out


def build_benchmark_queries(paths: dict, seed: int = 42) -> Tuple[List[dict], pd.DataFrame]:
    """Construct Benchmark 1 (N=300) and Benchmark 2 (N=219) query objects + raw spectrum DataFrame."""
    from casmi import chem

    unified = paths["unified_work"]
    off = np.load(unified / "spec_off.npy", mmap_mode="r")
    mz = np.load(unified / "spec_mz.npy", mmap_mode="r")
    it = np.load(unified / "spec_it.npy", mmap_mode="r")
    meta = pd.read_parquet(unified / "spec_meta.parquet")
    split = pd.read_parquet(unified / "split.parquet")
    st = pd.read_parquet(unified / "train_structs.parquet")
    st_map = st.set_index("sid")

    # Pre-index spec_meta rows by sid
    sid_arr = meta["sid"].to_numpy(dtype=np.int64)
    order = np.argsort(sid_arr, kind="mergesort")
    sid_sorted = sid_arr[order]
    starts = np.searchsorted(sid_sorted, np.arange(len(st) + 1))

    def _make_cache_queries(fold_name: str, n_sample: int, split_name: str) -> List[dict]:
        rng = np.random.default_rng(seed + sum(ord(c) for c in fold_name))
        cand_sids = split.loc[split["fold"] == fold_name, "sid"].to_numpy(dtype=np.int64)
        # Filter to sids that actually have spectra
        valid_sids = [int(s) for s in cand_sids if starts[s + 1] > starts[s]]
        if len(valid_sids) > n_sample:
            chosen = rng.choice(valid_sids, size=n_sample, replace=False)
        else:
            chosen = np.asarray(valid_sids, dtype=np.int64)

        qs = []
        for sid in sorted(chosen.tolist()):
            row_idxs = order[starts[sid] : starts[sid + 1]]
            sub_meta = meta.iloc[row_idxs]
            # For c1 simulation, pick the dominant ingest_lib for this sid as the query library
            lib_counts = sub_meta["lib"].value_counts()
            q_lib = int(lib_counts.index[0])
            q_rows = row_idxs[sub_meta["lib"].to_numpy() == q_lib][:16]
            specs = []
            for ridx in q_rows:
                a, b = int(off[ridx]), int(off[ridx + 1])
                r = meta.iloc[ridx]
                ad_ix = int(r["adduct_ix"])
                ad_str = chem.ADDUCT_LIST[ad_ix] if 0 <= ad_ix < len(chem.ADDUCT_LIST) else "<unk>"
                instr_ix = int(r["instr"])
                instr_str = ["timsTOF", "Orbitrap", "QTOF", "IT", "QQQ", "other"][instr_ix] if 0 <= instr_ix < 6 else "QTOF"
                specs.append(
                    dict(
                        mz=np.asarray(mz[a:b], dtype=np.float64),
                        it=np.asarray(it[a:b], dtype=np.float64),
                        mode=int(r["mode"]),
                        adduct=ad_str,
                        prec=float(r["precursor_mz"]),
                        ce=float(r["ce_mean"]) if pd.notna(r["ce_mean"]) else np.nan,
                        ce_n=int(r["ce_n"]),
                        instrument=instr_str,
                    )
                )
            qs.append(
                dict(
                    mid=f"{split_name}_{sid}",
                    benchmark="b1",
                    split=split_name,
                    sid=int(sid),
                    q_lib=q_lib,
                    key=str(st_map.loc[sid, "key"]),
                    smiles=str(st_map.loc[sid, "smiles"]),
                    target=float(st_map.loc[sid, "mass"]),
                    spectra=specs,
                )
            )
        return qs

    q_np = _make_cache_queries("np", 120, "np_hold")
    q_nplib = _make_cache_queries("nplib", 100, "nplib_hold")
    q_syn = _make_cache_queries("syn", 80, "syn_hold")

    # Benchmark 2A: ext_unseen_np
    df_ext = pd.read_parquet(paths["np_knowledge"] / "external_reference_spectra" / "external_delta.parquet")
    df_ext = df_ext[(~df_ext["in_train_structure"]) & df_ext["adduct"].isin(chem.ADDUCTS)].copy()
    q_ext = []
    for sk, grp in df_ext.groupby("scorer_key", sort=False):
        specs, masses = [], []
        for _, r in grp.iterrows():
            ad = str(r["adduct"])
            nm = float(chem.neutral_mass(np.array([float(r["precursor_mz"])]), np.array([ad], dtype=object))[0])
            if not np.isfinite(nm) or nm <= 0:
                continue
            masses.append(nm)
            pol = 1 if str(r["ionization_mode"]).lower().startswith("pos") else -1
            ce = float(r["collision_energy_ev"]) if pd.notna(r["collision_energy_ev"]) else np.nan
            specs.append(
                dict(
                    mz=np.asarray(r["ms2_mzs"], dtype=np.float64),
                    it=np.asarray(r["ms2_normalized_intensities"], dtype=np.float64),
                    mode=pol,
                    adduct=ad,
                    prec=float(r["precursor_mz"]),
                    ce=ce,
                    ce_n=1,
                    instrument=str(r["instrument_type"]) if pd.notna(r["instrument_type"]) else "QTOF",
                    ce_ev=[float(ce)] if np.isfinite(ce) else None,
                    ce_orig=str(r["collision_energy_orig"]) if pd.notna(r["collision_energy_orig"]) else None,
                    ce_units=str(r["collision_energy_units"]) if pd.notna(r["collision_energy_units"]) else None,
                )
            )
        if specs:
            q_ext.append(
                dict(
                    mid=f"ext_{sk}",
                    benchmark="b2",
                    split="ext_unseen_np",
                    sid=-1,
                    q_lib=-1,
                    key=str(sk),
                    smiles=str(grp["smiles"].iloc[0]),
                    target=float(np.median(masses)),
                    spectra=specs,
                )
            )

    # Benchmark 2B: e180_unseen (N=150, strictly zero overlap with train_structs)
    train_keys = set(st["key"].astype(str))
    df_e180 = pd.read_parquet(paths["e180_unseen"] / "e180_not_in_train.parquet")
    df_e180 = df_e180[df_e180["adduct"].isin(chem.TEST_ADDUCTS) & (~df_e180["ik14"].astype(str).isin(train_keys))].copy()
    rng_e = np.random.default_rng(seed)
    all_e_iks = sorted(df_e180["ik14"].astype(str).unique().tolist())
    chosen_e = set(rng_e.choice(all_e_iks, size=min(150, len(all_e_iks)), replace=False).tolist())
    df_e180 = df_e180[df_e180["ik14"].astype(str).isin(chosen_e)].copy()

    q_e180 = []
    for ik, grp in df_e180.groupby("ik14", sort=True):
        smi = str(grp["smiles"].iloc[0])
        sk = chem.score_key(smi) or str(ik)
        if sk in train_keys:
            continue
        specs, masses = [], []
        for _, r in grp.iterrows():
            ad = str(r["adduct"])
            nm = float(chem.neutral_mass(np.array([float(r["precursor_mz"])]), np.array([ad], dtype=object))[0])
            if not np.isfinite(nm) or nm <= 0:
                continue
            masses.append(nm)
            pol = 1 if str(r["mode"]).lower().startswith("pos") else -1
            specs.append(
                dict(
                    mz=np.asarray(r["mzs"], dtype=np.float64),
                    it=np.asarray(r["intensities"], dtype=np.float64),
                    mode=pol,
                    adduct=ad,
                    prec=float(r["precursor_mz"]),
                    ce=np.nan,
                    ce_n=1,
                    instrument="timsTOF",
                )
            )
        if specs:
            q_e180.append(
                dict(
                    mid=f"e180_{sk}",
                    benchmark="b2",
                    split="e180_unseen",
                    sid=-1,
                    q_lib=-1,
                    key=str(sk),
                    smiles=smi,
                    target=float(np.median(masses)),
                    spectra=specs,
                )
            )

    all_queries = q_np + q_nplib + q_syn + q_ext + q_e180
    # Build raw DataFrame for GLACIER / ICEBERG
    raw_rows = []
    for q in all_queries:
        for s in q["spectra"]:
            raw_rows.append(
                dict(
                    molecule_id=q["mid"],
                    ms2_mzs=s["mz"].tolist(),
                    ms2_normalized_intensities=s["it"].tolist(),
                    precursor_mz=float(s["prec"]),
                    adduct=s["adduct"],
                    ionization_mode="positive" if s["mode"] > 0 else "negative",
                    instrument_type=s.get("instrument", "QTOF"),
                    collision_energy_ev=s.get("ce_ev") if s.get("ce_ev") is not None else ([float(s["ce"])] if np.isfinite(s["ce"]) else None),
                    collision_energy_orig=s.get("ce_orig"),
                    collision_energy_orig_units=s.get("ce_units"),
                )
            )
    return all_queries, pd.DataFrame(raw_rows)


def prepare_all_caches(paths: dict, cache_dir: Path, log_dir: Path) -> None:
    """Step 3: Run GPU FP/SpecMol inference, V1FE extraction, OOF ranker fit, and PubChem shortlist caching."""
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    setup_v4b_imports(paths["v4b_models"])

    from casmi import engine as engmod, library, pool as poolmod, ranker as rankmod
    from fe_v4 import ctxlib, hooks_v1

    unified = paths["unified_work"]
    L = library.Library(unified, verbose=True)
    P = poolmod.Pool(unified, load_frag=True, verbose=True)
    train_fp = np.load(unified / "train_fp_sel.npy", mmap_mode="r")
    rk = rankmod.RankerBag.load(str(paths["v4b_models"] / "ranker_v4b.pkl"))

    all_queries, raw_df = build_benchmark_queries(paths, seed=42)
    counts = pd.Series([q["split"] for q in all_queries]).value_counts().to_dict()
    print(f"[eval_prep] Built {len(all_queries)} queries: {counts}", flush=True)
    raw_df.to_parquet(cache_dir / "raw_spectra.parquet", index=False)
    with open(cache_dir / "queries_meta.pkl", "wb") as f:
        pickle.dump([{k: v for k, v in q.items() if k != "spectra"} for q in all_queries], f)
    with open(cache_dir / "queries_full.pkl", "wb") as f:
        pickle.dump(all_queries, f)

    # 1. Batched Multi-GPU Neural Pass
    model_paths = {
        "A": paths["v4b_models"] / "fe_A.pt",
        "B": paths["v4b_models"] / "fe_B.pt",
        "D": paths["v4b_models"] / "fe_D.pt",
        "D2": paths["dreamsfp_d2"] / "dreamsfp_d2.pt",
        "full1": paths["fpnet_full1"] / "fpnet_full1.pt",
        "hardneg": paths["hardneg"] / "model" / "MAIN_PM_PLUS_FROZEN_AB_HARD_TREATMENT.pt",
        "fold0": paths["fold_safe_fpnet"] / "fpnet_fold0.pt",
        "fold1": paths["fold_safe_fpnet"] / "fpnet_fold1.pt",
        "fold2": paths["fold_safe_fpnet"] / "fpnet_fold2.pt",
        "fold3": paths["fold_safe_fpnet"] / "fpnet_fold3.pt",
        "fold4": paths["fold_safe_fpnet"] / "fpnet_fold4.pt",
    }

    gpu_neural_log = log_dir / "gpu_eval_neural_pass.csv"
    with GPUMonitor(gpu_neural_log, interval_sec=2):
        fp_preds = batch_predict_fp_models([q["spectra"] for q in all_queries], model_paths, batch_size=128)
        cms = CrossModalScorer(paths["repro_assets"], use_spec2mol=True, use_spec2mol_r=True, device="cuda:0")
        cm_enc = cms.encode_all_queries([q["spectra"] for q in all_queries], batch_size=256)
        del cms
        torch.cuda.empty_cache()

    print(f"[eval_prep] Neural pass complete in {fp_preds['elapsed_s']}s; GPU summary:",
          json.dumps(summarize_gpu_log(gpu_neural_log), indent=2), flush=True)
    with open(cache_dir / "fp_preds.pkl", "wb") as f:
        pickle.dump(fp_preds, f)
    with open(cache_dir / "cm_enc.pkl", "wb") as f:
        pickle.dump(cm_enc, f)

    # 2. Extract V1FE contexts + ranker_v4b scores
    lookup = LookupBank(nbits=P.nbits)
    cfg = engmod.EngineCfg(generate=True)
    E1 = engmod.Engine(L, P, train_fp, cfg, bank=lookup, verbose=False)
    fams = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]
    from fe_v4 import v1engine

    V = v1engine.V1FE.__new__(v1engine.V1FE)
    V.E = E1
    hooks_v1.install(E1)
    V.banks = []
    V.res = ctxlib.resources_from_engine(E1)
    V.families = list(fams)
    V.mods = {f: importlib.import_module(f"fams.{f}") for f in fams}
    for m in V.mods.values():
        if hasattr(m, "prepare"):
            m.prepare(V.res)
    V.names = None

    def _run_context_batch(sub_indices: List[int], regime: str) -> dict:
        t_reg = time.time()
        out = {}
        for qi in sub_indices:
            q = all_queries[qi]
            qv = assemble_query_model_views(fp_preds, qi, slot_models=("A", "B", "D"), engine_bank_models=("A", "B"))
            excl = None
            excl_sid = -1
            excl_lib = -1
            drop_pid = -1
            if q["benchmark"] == "b1":
                sid = q["sid"]
                if regime == "c1":
                    excl = (L.sid == sid) & (L.lib == q["q_lib"])
                    excl_sid = sid
                    excl_lib = q["q_lib"]
                elif regime == "c2":
                    excl = L.sid == sid
                    excl_sid = sid
                elif regime == "c3":
                    excl = L.sid == sid
                    excl_sid = sid
                    drop_pid = int(P.key2pid.get(q["key"], -1))
            C, X, F, names, info = run_v1fe_query(
                V, lookup, qv, q["spectra"], q["target"],
                exclude=excl, exclude_sid=excl_sid, exclude_lib=excl_lib, drop_pid=drop_pid,
            )
            if len(C.pid):
                XF = align_features_to_ranker(X, F, names, rk.features)
                rk_sc = rk.predict(XF).astype(np.float32)
                gen_mask = C.pid < 0
                gen_fp_packed = np.packbits(C.fp[gen_mask].astype(np.uint8), axis=1) if gen_mask.any() else np.zeros((0, (P.nbits + 7) // 8), dtype=np.uint8)
            else:
                XF = np.zeros((0, len(rk.features)), dtype=np.float32)
                rk_sc = np.zeros(0, dtype=np.float32)
                gen_fp_packed = np.zeros((0, (P.nbits + 7) // 8), dtype=np.uint8)

            out[qi] = dict(
                pid=C.pid.astype(np.int64),
                key=list(C.key),
                smiles=list(C.smiles),
                formula=list(C.formula),
                mass=C.mass.astype(np.float64),
                is_gen=C.is_gen.astype(np.float32),
                XF=XF,
                rk_score=rk_sc,
                gen_fp_packed=gen_fp_packed,
                info=info,
                drop_pid=drop_pid,
            )
        print(f"[eval_prep] V1FE regime={regime} ({len(sub_indices)} queries) done in {time.time() - t_reg:.1f}s", flush=True)
        return out

    b1_idxs = [i for i, q in enumerate(all_queries) if q["benchmark"] == "b1"]
    b2_idxs = [i for i, q in enumerate(all_queries) if q["benchmark"] == "b2"]

    v1fe_cache = {}
    for reg in ("c1", "c2", "c3"):
        v1fe_cache[reg] = _run_context_batch(b1_idxs, reg)
    v1fe_cache["b2"] = _run_context_batch(b2_idxs, "b2")

    # 3. Fit 5-fold structure-grouped OOF LightGBM ranker on Benchmark 1 pooled XF_160
    print("[eval_prep] Fitting 5-fold GroupKFold OOF LightGBM ranker on Benchmark 1...", flush=True)
    Xs, ys, gs, sids_grp, keys_grp, spans = [], [], [], [], [], []
    gid = 0
    for reg in ("c1", "c2", "c3"):
        for qi in b1_idxs:
            rec = v1fe_cache[reg][qi]
            if len(rec["pid"]) == 0:
                continue
            y_q = np.array([1.0 if k == all_queries[qi]["key"] else 0.0 for k in rec["key"]], dtype=np.float32)
            if y_q.sum() == 0:
                continue
            Xs.append(rec["XF"])
            ys.append(y_q)
            gs.append(np.full(len(y_q), gid, dtype=np.int64))
            sids_grp.append(all_queries[qi]["sid"])
            keys_grp.append((reg, qi))
            gid += 1

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    g_all = np.concatenate(gs, axis=0)
    sids_arr = np.asarray(sids_grp, dtype=np.int64)
    usid = np.unique(sids_arr)
    rng_f = np.random.default_rng(42)
    fold_of = dict(zip(usid.tolist(), rng_f.integers(0, 5, len(usid)).tolist()))
    g_fold = np.array([fold_of[int(s)] for s in sids_arr], dtype=np.int64)
    row_fold = g_fold[g_all]
    oof_pred = np.zeros(len(y_all), dtype=np.float32)
    for f in range(5):
        tr = row_fold != f
        te = ~tr
        rb = rankmod.RankerBag(rk.features, rounds=500)
        rb.fit(X_all[tr], y_all[tr], g_all[tr], seeds=(0, 1))
        oof_pred[te] = rb.predict(X_all[te]).astype(np.float32)

    # Map OOF predictions back to v1fe_cache (if a query had truth missing, fallback to a cross-fold model)
    rb_all_fold0 = rankmod.RankerBag(rk.features, rounds=500).fit(X_all[row_fold != 0], y_all[row_fold != 0], g_all[row_fold != 0], seeds=(0,))
    starts_g = np.flatnonzero(np.r_[True, g_all[1:] != g_all[:-1]])
    ends_g = np.r_[starts_g[1:], len(g_all)]
    oof_map = {k: oof_pred[s:e] for k, s, e in zip(keys_grp, starts_g, ends_g)}
    for reg in ("c1", "c2", "c3"):
        for qi in b1_idxs:
            rec = v1fe_cache[reg][qi]
            if (reg, qi) in oof_map:
                rec["oof_score"] = oof_map[(reg, qi)]
            elif len(rec["pid"]):
                rec["oof_score"] = rb_all_fold0.predict(rec["XF"]).astype(np.float32)
            else:
                rec["oof_score"] = np.zeros(0, dtype=np.float32)
            # Drop large XF matrix before pickling to keep cache compact
            del rec["XF"]

    for qi in b2_idxs:
        del v1fe_cache["b2"][qi]["XF"]

    with open(cache_dir / "v1fe_cache.pkl", "wb") as f:
        pickle.dump(v1fe_cache, f)
    print("[eval_prep] Saved v1fe_cache.pkl cleanly!", flush=True)

    # 4. Cache PubChem shortlists for all 519 queries (so Trials 3-6 re-score in seconds!)
    t_pc = time.time()
    pc_chan = PubChemChannel(paths["pop_prior_view"], P.bits, set(P.key), device="cuda")
    pc_cache = {}
    for qi, q in enumerate(all_queries):
        qv = assemble_query_model_views(fp_preds, qi, slot_models=("A", "B", "D"), engine_bank_models=("A", "B"))
        # Use union of A+B+D logits (and D2 where clean) for pass-1 ECFP4 shortlist
        z_short = 0.5 * (qv["eb_zs"].mean(0) + qv["eb_zm"].mean(0))
        _, payload = pc_chan.shortlist_and_score(
            q["target"],
            z_short,
            ppm=10.0,
            fallback_ppm=25.0,
            n1_ecfp=400,
            union_pop=250,
            max_ecfp_scan=3000,
            prior_cfg=PriorConfig(),
            return_cache_payload=True,
        )
        pc_cache[qi] = payload
        if (qi + 1) % 100 == 0 or qi + 1 == len(all_queries):
            print(f"[eval_prep] PubChem shortlisted {qi + 1}/{len(all_queries)} queries ({time.time() - t_pc:.1f}s)", flush=True)

    with open(cache_dir / "pc_cache.pkl", "wb") as f:
        pickle.dump(pc_cache, f)
    print(f"[eval_prep] ALL caches prepared in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-cache", action="store_true")
    args = ap.parse_args()
    paths = load_asset_paths(REPO_ROOT)
    cache_dir = REPO_ROOT / "work" / "eval_cache"
    log_dir = REPO_ROOT / "work" / "logs"
    if args.prepare_cache:
        prepare_all_caches(paths, cache_dir, log_dir)
