"""Phase 2 Runner: Cache E1 FPs / V1FE / 106M PubChem / Simulators & Run Trials P3-1a..P3-1d."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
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

from src.eval_v2_suite import (
    compute_lb_proxy,
    load_v2_asset_paths,
    score_ranked_lists,
    setup_v4b_imports,
)
from src.fusion import build_n1a_proxy_raw_df, rerank_with_simulators
from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pretrained_pipeline import (
    LookupBank,
    align_features_to_ranker,
    assemble_query_model_views,
    batch_predict_fp_models,
    run_v1fe_query,
)
from src.pubchem_channel import (
    MergeConfig,
    PriorConfig,
    PubChemChannel,
    _decode_ik14_array,
    compute_prior_vector,
    merge_main_and_pubchem,
)


def _z_arr(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if len(a) < 2 or a.std() <= 1e-9:
        return np.zeros_like(a)
    return (a - a.mean()) / a.std()


def query_logit_vec(preds: dict, qi: int, model_names: Sequence[str]) -> np.ndarray:
    """Average model logits with std-normalization scaled to (A, B) ref std (zero-mean bug avoided)."""
    m0, m1 = preds["m_spans"][qi]
    s0, s1 = preds["s_spans"][qi]
    vecs = []
    for nm in model_names:
        zs, _, zm, _ = preds["per_model"][nm]
        v_s = zs[s0:s1].mean(0) if s1 > s0 else np.zeros(zs.shape[1], dtype=np.float32)
        v_m = zm[m0:m1].mean(0) if m1 > m0 else v_s
        v = 0.5 * (v_s + v_m)
        sd = float(v.std())
        if sd > 1e-6:
            v = v / sd
        vecs.append(v.astype(np.float32))
    out = np.mean(vecs, axis=0).astype(np.float32)
    ref_stds = []
    for nm in ("A", "B"):
        zs, _, zm, _ = preds["per_model"][nm]
        v_s = zs[s0:s1].mean(0) if s1 > s0 else np.zeros(zs.shape[1], dtype=np.float32)
        v_m = zm[m0:m1].mean(0) if m1 > m0 else v_s
        ref_stds.append(float((0.5 * (v_s + v_m)).std()))
    ref_sd = float(np.mean(ref_stds))
    cur_sd = float(out.std())
    if cur_sd > 1e-6 and ref_sd > 1e-6:
        out = (out * (ref_sd / cur_sd)).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Step 1: Batched Dual-GPU FP Inference Cache
# ---------------------------------------------------------------------------
def step_cache_fps(paths: dict, cache_dir: Path, log_dir: Path) -> None:
    out_path = cache_dir / "e1_fp_preds.pkl"
    if out_path.is_file():
        print(f"[Step 1] {out_path} already exists, skipping.", flush=True)
        return
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    model_paths = {
        "A": paths["v4b_models"] / "fe_A.pt",
        "B": paths["v4b_models"] / "fe_B.pt",
        "D": paths["v4b_models"] / "fe_D.pt",
        "full1": paths["fpnet_full1"] / "fpnet_full1.pt",
        "fold0": paths["fold_safe_fpnet"] / "fpnet_fold0.pt",
        "fold1": paths["fold_safe_fpnet"] / "fpnet_fold1.pt",
        "fold2": paths["fold_safe_fpnet"] / "fpnet_fold2.pt",
        "fold3": paths["fold_safe_fpnet"] / "fpnet_fold3.pt",
        "fold4": paths["fold_safe_fpnet"] / "fpnet_fold4.pt",
    }
    log_path = log_dir / "gpu_p3_e1_fp.csv"
    with GPUMonitor(log_path, interval_sec=2):
        fp_preds = batch_predict_fp_models([q["spectra"] for q in queries], model_paths, batch_size=128)
    summ = summarize_gpu_log(log_path)
    print(f"[Step 1] Cached {len(queries)} queries FP logits in {fp_preds['elapsed_s']}s | GPU: {json.dumps(summ)}", flush=True)
    pickle.dump(fp_preds, open(out_path, "wb"))
    _update_gpu_telemetry("phase3_e1_fp_cache", summ)


# ---------------------------------------------------------------------------
# Step 2: Sequential V1FE + ranker_v4b Cache
# ---------------------------------------------------------------------------
DEFAULT_V1FE_SPLITS = [
    "np_hold_c1",
    "np_hold_c2",
    "np_hold_c3",
    "nplib_hold_c1",
    "nplib_hold_c2",
    "ext_unseen_large",
]


def step_cache_v1fe(paths: dict, cache_dir: Path, splits_to_run: Optional[List[str]] = None) -> None:
    out_path = cache_dir / "e1_v1fe_cache.pkl"
    splits_req = splits_to_run or list(DEFAULT_V1FE_SPLITS)
    missing_splits = [s for s in splits_req if not (cache_dir / f"v1fe_{s}.pkl").is_file()]
    if not missing_splits and out_path.is_file():
        print(f"[Step 2] {out_path} and all split caches already exist, skipping.", flush=True)
        return
    if not missing_splits:
        merged = {s: pickle.load(open(cache_dir / f"v1fe_{s}.pkl", "rb")) for s in DEFAULT_V1FE_SPLITS if (cache_dir / f"v1fe_{s}.pkl").is_file()}
        pickle.dump(merged, open(out_path, "wb"))
        print(f"[Step 2] Merged {len(merged)} split caches into {out_path}", flush=True)
        return

    from casmi import engine as engmod, library, pool as poolmod, ranker as rankmod
    from fe_v4 import ctxlib, hooks_v1, v1engine

    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    fp_preds = pickle.load(open(cache_dir / "e1_fp_preds.pkl", "rb"))
    unified = paths["unified_work"]
    P = poolmod.Pool(str(unified), load_frag=True, verbose=True)
    L = library.Library(str(unified), verbose=True)
    train_fp = np.load(unified / "train_fp_sel.npy", mmap_mode="r")
    rk = rankmod.RankerBag.load(str(paths["v4b_models"] / "ranker_v4b.pkl"))

    pool_pop = {
        "lsid": np.load(paths["pop_prior_view"] / "pool_lsid.npy", mmap_mode="r"),
        "lpmid": np.load(paths["pop_prior_view"] / "pool_lpmid.npy", mmap_mode="r"),
        "np": np.load(paths["pop_prior_view"] / "pool_np.npy", mmap_mode="r"),
        "lotus_refs": np.load(paths["pop_prior_view"] / "pool_lotus_refs.npy", mmap_mode="r"),
        "lsynonyms": np.load(paths["pop_prior_view"] / "pool_lsynonyms.npy", mmap_mode="r"),
        "src_mask": np.load(paths["pop_prior_view"] / "pool_src_mask.npy", mmap_mode="r"),
    }

    lookup = LookupBank(nbits=P.nbits)
    E1 = engmod.Engine(L, P, train_fp, engmod.EngineCfg(generate=True), bank=lookup, verbose=False)
    fams = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]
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

    z_vecs = {}
    for qi in range(len(queries)):
        if queries[qi]["panel"] == "timstof_np_250":
            continue
        z_vecs[qi] = {
            "trio": query_logit_vec(fp_preds, qi, ("A", "B", "D")),
            "fold5": query_logit_vec(fp_preds, qi, ("fold0", "fold1", "fold2", "fold3", "fold4")),
            "full1_fold5": query_logit_vec(fp_preds, qi, ("full1", "fold0", "fold1", "fold2", "fold3", "fold4")),
        }

    def _run_panel_regime(idxs: List[int], reg: str, sname: str) -> Dict[int, dict]:
        t_reg = time.time()
        out = {}
        for idx_pos, qi in enumerate(idxs):
            q = queries[qi]
            qv = assemble_query_model_views(fp_preds, qi, slot_models=("A", "B", "D"), engine_bank_models=("A", "B"))
            excl = None
            excl_sid = -1
            excl_lib = -1
            drop_pid = -1
            if q["sid"] >= 0:
                sid = int(q["sid"])
                if reg == "c1":
                    excl = (L.sid == sid) & (L.lib == q["q_lib"])
                    excl_sid = sid
                    excl_lib = int(q["q_lib"])
                elif reg == "c2":
                    excl = L.sid == sid
                    excl_sid = sid
                elif reg == "c3":
                    excl = L.sid == sid
                    excl_sid = sid
                    drop_pid = int(P.key2pid.get(q["key"], -1))
            C, X, F, names, info = run_v1fe_query(
                V, lookup, qv, q["spectra"], q["target"],
                exclude=excl, exclude_sid=excl_sid, exclude_lib=excl_lib, drop_pid=drop_pid,
            )
            lib_max = float(info.get("lib_max", 0.0))
            best_fz = {"trio": -np.inf, "fold5": -np.inf, "full1_fold5": -np.inf}

            if len(C.pid):
                XF = align_features_to_ranker(X, F, names, rk.features)
                rk_sc = rk.predict(XF).astype(np.float64)
                order = np.argsort(-rk_sc, kind="stable")
                seen_k, idx_sel = set(), []
                for idx in order:
                    k = str(C.key[idx])
                    if k not in seen_k:
                        seen_k.add(k)
                        idx_sel.append(idx)
                    if len(idx_sel) >= 80:
                        break
                idx_arr = np.asarray(idx_sel, dtype=np.int64)
                pids = C.pid[idx_arr]
                pos_pids = np.maximum(pids, 0)
                pvec = compute_prior_vector(
                    pool_pop["lsid"][pos_pids],
                    pool_pop["lpmid"][pos_pids],
                    pool_pop["np"][pos_pids],
                    pool_pop["lotus_refs"][pos_pids],
                    pool_pop["lsynonyms"][pos_pids],
                    pool_pop["src_mask"][pos_pids],
                    PriorConfig(lam_pop=0.15, w_np=0.0, w_lotus=0.0),
                )
                pvec[pids < 0] = 0.0

                pool_only_pids = C.pid[C.pid >= 0]
                gen_mask = C.pid < 0
                fps_pool = P.fps(pool_only_pids).astype(np.float32) if len(pool_only_pids) else None
                fps_gen = C.fp[gen_mask].astype(np.float32) if (gen_mask.any() and hasattr(C, "fp") and C.fp is not None) else None
                for zname, zv in z_vecs[qi].items():
                    vals = []
                    if fps_pool is not None:
                        vals.append(float(np.max(fps_pool @ zv)))
                    if fps_gen is not None:
                        vals.append(float(np.max(fps_gen @ zv)))
                    if vals:
                        best_fz[zname] = max(vals)

                out[qi] = dict(
                    pids=pids,
                    keys=[str(C.key[i]) for i in idx_arr],
                    smiles=[str(C.smiles[i]) for i in idx_arr],
                    formulas=[str(C.formula[i]) for i in idx_arr],
                    rk_scores=rk_sc[idx_arr],
                    pvec=pvec.astype(np.float32),
                    lib_max=lib_max,
                    best_fz=best_fz,
                    n_cand=int(len(C.pid)),
                )
            else:
                out[qi] = dict(
                    pids=np.zeros(0, dtype=np.int64),
                    keys=[], smiles=[], formulas=[],
                    rk_scores=np.zeros(0, dtype=np.float64),
                    pvec=np.zeros(0, dtype=np.float32),
                    lib_max=lib_max,
                    best_fz=best_fz,
                    n_cand=0,
                )
            if (idx_pos + 1) % 40 == 0 or (idx_pos + 1) == len(idxs):
                print(f"[Step 2] {sname} {idx_pos + 1}/{len(idxs)} ({time.time() - t_reg:.1f}s)", flush=True)
        return out

    panel_map = {p: [i for i, q in enumerate(queries) if q["panel"] == p] for p in set(q["panel"] for q in queries)}
    split_defs = {
        "np_hold_c1": (panel_map["np_hold"], "c1"),
        "np_hold_c2": (panel_map["np_hold"], "c2"),
        "np_hold_c3": (panel_map["np_hold"], "c3"),
        "nplib_hold_c1": (panel_map["nplib_hold"], "c1"),
        "nplib_hold_c2": (panel_map["nplib_hold"], "c2"),
        "ext_unseen_large": (panel_map["ext_unseen_large"], "b2"),
    }
    for sname in missing_splits:
        idxs, reg = split_defs[sname]
        res_s = _run_panel_regime(idxs, reg, sname)
        tmp_p = cache_dir / f"v1fe_{sname}.tmp.pkl"
        fin_p = cache_dir / f"v1fe_{sname}.pkl"
        pickle.dump(res_s, open(tmp_p, "wb"))
        os.replace(tmp_p, fin_p)
        print(f"[Step 2] Saved {fin_p}", flush=True)

    # Merge if all 6 default splits are now present
    if all((cache_dir / f"v1fe_{s}.pkl").is_file() for s in DEFAULT_V1FE_SPLITS):
        merged = {s: pickle.load(open(cache_dir / f"v1fe_{s}.pkl", "rb")) for s in DEFAULT_V1FE_SPLITS}
        tmp_m = cache_dir / "e1_v1fe_cache.tmp.pkl"
        pickle.dump(merged, open(tmp_m, "wb"))
        os.replace(tmp_m, out_path)
        print(f"[Step 2] Merged all 6 splits into {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Step 3: Full 106M PubChem Cache (single GPU pass for trio, fold5, full1_fold5)
# ---------------------------------------------------------------------------
def step_cache_pubchem(paths: dict, cache_dir: Path, log_dir: Path) -> None:
    out_path = cache_dir / "pc106m_cache.pkl"
    if out_path.is_file():
        print(f"[Step 3] {out_path} already exists, skipping.", flush=True)
        return
    from casmi import chem, pool as poolmod

    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    fp_preds = pickle.load(open(cache_dir / "e1_fp_preds.pkl", "rb"))
    P = poolmod.Pool(str(paths["unified_work"]), load_frag=False, verbose=False)
    pool_keys = set(P.key)

    pc_chan = PubChemChannel(
        paths["pop_prior_view"],
        P.bits,
        pool_keys,
        device="cuda",
        fp_index_dir=paths["pop_prior"],  # REAL non-symlinked dir!
    )
    assert pc_chan.has_fp_shards, "Expected 106M .bin shards!"

    # Precompute Z_mat per query (10226, 3) -> [trio, fold5, full1_fold5]
    z_mats = []
    for qi in range(len(queries)):
        zt = query_logit_vec(fp_preds, qi, ("A", "B", "D"))
        zf = query_logit_vec(fp_preds, qi, ("fold0", "fold1", "fold2", "fold3", "fold4"))
        zff = query_logit_vec(fp_preds, qi, ("full1", "fold0", "fold1", "fold2", "fold3", "fold4"))
        z_mats.append(np.stack([zt, zf, zff], axis=1).astype(np.float32))

    # Helper: score packed uint8 (n, nbytes) against Z_mat (nbits, 3) on GPU
    shifts = torch.arange(7, -1, -1, device="cuda", dtype=torch.uint8)

    def _score_mat(fp_packed: np.ndarray, Z_t: torch.Tensor, chunk: int = 8192) -> np.ndarray:
        n = len(fp_packed)
        if n == 0:
            return np.zeros((0, Z_t.shape[1]), dtype=np.float32)
        out = np.empty((n, Z_t.shape[1]), dtype=np.float32)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            pk = torch.as_tensor(np.ascontiguousarray(fp_packed[s:e]), device="cuda", dtype=torch.uint8)
            bits = ((pk.unsqueeze(-1) >> shifts) & 1).reshape(e - s, -1)[:, : pc_chan.nbits].float()
            out[s:e] = (bits @ Z_t).cpu().numpy()
        return out

    t0 = time.time()
    pc_cache = {}
    log_path = log_dir / "gpu_p3_pc106m.csv"
    with GPUMonitor(log_path, interval_sec=2):
        target_qis = [qi for qi, q in enumerate(queries) if q["panel"] != "timstof_np_250"]
        for cnt, qi in enumerate(target_qis):
            q = queries[qi]
            hits = pc_chan.fetch_window_metadata(q["target"], ppm=10.0, fallback_ppm=25.0)
            n_win = len(hits["mass"])
            if n_win == 0:
                pc_cache[qi] = dict(n_win=0)
                continue

            Z_t = torch.as_tensor(z_mats[qi], dtype=torch.float32, device="cuda")
            tier_mask = hits["origin"] == 0
            fz_mat = np.full((n_win, 3), -np.inf, dtype=np.float32)
            formulas = np.empty(n_win, dtype=object)
            formulas[:] = ""
            if tier_mask.any():
                tier_rows = hits["source_row"][tier_mask]
                n_tier = len(tier_rows)
                tier_fz = np.empty((n_tier, 3), dtype=np.float32)
                tier_fm: List[str] = []
                for s in range(0, n_tier, 16384):
                    e = min(s + 16384, n_tier)
                    packed, fm_bytes, status = pc_chan.fp_index.get(tier_rows[s:e], view="public")
                    cfz = _score_mat(packed, Z_t)
                    cfz[status != 0] = -np.inf
                    tier_fz[s:e] = cfz
                    tier_fm.extend(b.decode("ascii", errors="ignore").strip("\x00") for b in fm_bytes)
                fz_mat[tier_mask] = tier_fz
                formulas[tier_mask] = tier_fm

            for idx in np.flatnonzero(~tier_mask):
                s = str(hits["smiles"][idx])
                rfp = chem.raw_fingerprint(s)
                p = chem.mol_props(s)
                if rfp is not None and p is not None:
                    fz_mat[idx] = rfp[pc_chan.bits].astype(np.float32) @ z_mats[qi]
                    formulas[idx] = p[0]

            # Keep union of top-5000 by fz (each vec) + top-300 by pop_raw -> then keep top-200 union for fast exact ablations
            ok_idx = np.flatnonzero(np.isfinite(fz_mat[:, 0]))
            if len(ok_idx) == 0:
                pc_cache[qi] = dict(n_win=n_win)
                continue

            # Compute exact window stats (mean, std) over ok_idx or n1=5000 shortlist matching PubChemChannel!
            pop_base = compute_prior_vector(
                hits["lsid"], hits["lpmid"], hits["np"], hits["lotus_refs"], hits["lsynonyms"], hits["src_mask"],
                PriorConfig(lam_pop=0.25, w_np=1.0, w_lotus=0.5, w_lsyn=0.5),
            )
            short_sets = []
            vec_stats = {}
            for vi, vname in enumerate(("trio", "fold5", "full1_fold5")):
                fz_v = fz_mat[:, vi]
                if len(ok_idx) > 5000:
                    top_f = ok_idx[np.argpartition(-fz_v[ok_idx], 4999)[:5000]]
                    k_p = min(200, len(ok_idx))
                    top_p = ok_idx[np.argpartition(-pop_base[ok_idx], k_p - 1)[:k_p]]
                    sh = np.union1d(top_f, top_p)
                else:
                    sh = ok_idx
                f_sh = fz_v[sh].astype(np.float64)
                mu, sd = float(f_sh.mean()), float(f_sh.std())
                vec_stats[vname] = (mu, sd)
                # Keep top-120 by raw fz and top-120 by z + 0.25 * pop_base
                z_v = (f_sh - mu) / (sd + 1e-9)
                sc_v = z_v + 0.25 * pop_base[sh]
                k_top = min(120, len(sh))
                short_sets.append(sh[np.argpartition(-fz_v[sh], k_top - 1)[:k_top]])
                short_sets.append(sh[np.argpartition(-sc_v, k_top - 1)[:k_top]])

            kept = np.unique(np.concatenate(short_sets))
            # Precompute canonical score_key for kept candidates
            sks = np.empty(len(kept), dtype=object)
            for j, idx in enumerate(kept):
                smi = str(hits["smiles"][idx])
                sks[j] = chem.score_key(smi) or str(hits["ik14"][idx])

            pc_cache[qi] = dict(
                n_win=int(n_win),
                vec_stats=vec_stats,
                fz_mat=fz_mat[kept].astype(np.float32),
                smiles=np.asarray([hits["smiles"][i] for i in kept], dtype=object),
                ik14=hits["ik14"][kept],
                sk=sks,
                formula=formulas[kept],
                lsid=hits["lsid"][kept],
                lpmid=hits["lpmid"][kept],
                np=hits["np"][kept],
                lotus_refs=hits["lotus_refs"][kept],
                lsynonyms=hits["lsynonyms"][kept],
                src_mask=hits["src_mask"][kept],
            )
            if (cnt + 1) % 100 == 0 or (cnt + 1) == len(target_qis):
                print(f"[Step 3] PubChem 106M scored {cnt + 1}/{len(target_qis)} ({time.time() - t0:.1f}s)", flush=True)

    summ = summarize_gpu_log(log_path)
    print(f"[Step 3] Done in {time.time() - t0:.1f}s | GPU: {json.dumps(summ)}", flush=True)
    pickle.dump(pc_cache, open(out_path, "wb"))
    _update_gpu_telemetry("phase3_pc106m_cache", summ)


# ---------------------------------------------------------------------------
# Fast Ranked-List Builder from Cached E1 + PubChem
# ---------------------------------------------------------------------------
def build_e1_merged_lists(
    queries: List[dict],
    v1fe_cache: dict,
    pc_cache: dict,
    pool_keys: Set[str],
    mu_pool_pop: float = 0.15,
    lock_pool_pop_on_lib: bool = False,
    pc_vec_name: str = "trio",
    prior_cfg: Optional[PriorConfig] = None,
    merge_cfg: Optional[MergeConfig] = None,
    top_n_main: int = 45,
    top_k_pc: int = 45,
) -> Dict[str, Dict[int, List[dict]]]:
    prior_cfg = prior_cfg or PriorConfig()
    merge_cfg = merge_cfg or MergeConfig(max_k=45)
    v_idx = {"trio": 0, "fold5": 1, "full1_fold5": 2}[pc_vec_name]

    out_by_split: Dict[str, Dict[int, List[dict]]] = {}
    for split_name, reg_dict in v1fe_cache.items():
        res_split: Dict[int, List[dict]] = {}
        for qi, rec in reg_dict.items():
            q = queries[qi]
            lib_max = rec["lib_max"]
            n_m = len(rec["pids"])
            main_items: List[dict] = []
            if n_m > 0:
                use_n = min(top_n_main, n_m)
                pids = rec["pids"][:use_n]
                rk_sub = rec["rk_scores"][:use_n]
                pvec_sub = rec["pvec"][:use_n]
                z_main = _z_arr(rk_sub)

                if lock_pool_pop_on_lib and lib_max >= merge_cfg.lib_tau:
                    eff_mu = 0.0
                else:
                    eff_mu = mu_pool_pop

                final_main = z_main + eff_mu * (pvec_sub / 0.15)  # rec["pvec"] was computed with lam=0.15
                is_gen = pids < 0
                pool_pos = np.where(~is_gen)[0]
                gen_pos = np.where(is_gen)[0]
                new_ord = np.empty(use_n, dtype=np.int64)
                new_ord[gen_pos] = gen_pos
                if eff_mu > 0:
                    new_ord[pool_pos] = pool_pos[np.argsort(-final_main[pool_pos], kind="stable")]
                else:
                    new_ord[pool_pos] = pool_pos
                    final_main = rk_sub  # preserve raw ranker margin when unlocked=False

                for ir in new_ord:
                    main_items.append(
                        dict(
                            smiles=rec["smiles"][ir],
                            key=rec["keys"][ir],
                            formula=rec["formulas"][ir],
                            score=float(final_main[ir]),
                            source="gen" if pids[ir] < 0 else "pool",
                            lib_max=lib_max,
                        )
                    )

            pc_entry = pc_cache.get(qi, {})
            if lib_max >= merge_cfg.lib_tau or pc_entry.get("n_win", 0) == 0 or "fz_mat" not in pc_entry:
                res_split[qi] = main_items[: merge_cfg.max_k]
                continue

            fz = pc_entry["fz_mat"][:, v_idx].astype(np.float64)
            mu, sd = pc_entry["vec_stats"][pc_vec_name]
            z_sc = (fz - mu) / (sd + 1e-9)
            pop = compute_prior_vector(
                pc_entry["lsid"], pc_entry["lpmid"], pc_entry["np"],
                pc_entry["lotus_refs"], pc_entry["lsynonyms"], pc_entry["src_mask"],
                prior_cfg,
            ).astype(np.float64)
            sc = z_sc + prior_cfg.lam_pop * pop
            order = np.argsort(-sc, kind="stable")

            truth_key = q["key"]
            is_c3 = split_name.endswith("_c3")
            out_smi, out_keys, out_form, out_sc = [], [], [], []
            seen = set()
            fz_top, top_sc, top_pop = None, None, 0.0
            for j in order:
                sk = str(pc_entry["sk"][j])
                ik = str(pc_entry["ik14"][j])
                if not sk or sk in seen:
                    continue
                seen.add(sk)
                in_pool = (sk in pool_keys) or (ik in pool_keys)
                if in_pool and not (is_c3 and (sk == truth_key or ik == truth_key)):
                    continue
                if top_sc is None:
                    top_sc = float(sc[j])
                    top_pop = float(pop[j])
                if fz_top is None or float(fz[j]) > fz_top:
                    fz_top = float(fz[j])
                out_smi.append(str(pc_entry["smiles"][j]))
                out_keys.append(sk)
                out_form.append(str(pc_entry["formula"][j]))
                out_sc.append(float(sc[j]))
                if len(out_smi) >= top_k_pc:
                    break

            pc_res = dict(
                smiles=out_smi, keys=out_keys, formulas=out_form, scores=out_sc,
                fz_top=fz_top, top_sc=top_sc, top_pop=top_pop, n_win=pc_entry["n_win"],
            )
            best_fz = rec["best_fz"][pc_vec_name]
            merged = merge_main_and_pubchem(main_items, pc_res, lib_max, best_fz, cfg=merge_cfg)
            for it in merged:
                it.setdefault("lib_max", lib_max)
            res_split[qi] = merged
        out_by_split[split_name] = res_split
    return out_by_split


def eval_splits_dict(
    queries: List[dict],
    lists_by_split: Dict[str, Dict[int, List[dict]]],
    extra_filter_ext: bool = True,
) -> dict:
    metrics = {}
    for sname, qmap in lists_by_split.items():
        qis = sorted(qmap.keys())
        ranked = [[it["key"] for it in qmap[qi]] for qi in qis]
        truths = [queries[qi]["key"] for qi in qis]
        metrics[sname] = score_ranked_lists(ranked, truths)

    if "ext_unseen_large" in lists_by_split and extra_filter_ext:
        qmap = lists_by_split["ext_unseen_large"]
        for sub_key, cond_fn in [
            ("ext_unseen_np_69", lambda q: q.get("subsplit") == "ext_unseen_np"),
            ("ext_c2", lambda q: q.get("ext_regime") == "ext_c2"),
            ("ext_c3", lambda q: q.get("ext_regime") == "ext_c3"),
        ]:
            sub_qis = [qi for qi in sorted(qmap.keys()) if cond_fn(queries[qi])]
            if sub_qis:
                metrics[sub_key] = score_ranked_lists(
                    [[it["key"] for it in qmap[qi]] for qi in sub_qis],
                    [queries[qi]["key"] for qi in sub_qis],
                )
    metrics["LB_PROXY"] = compute_lb_proxy(metrics)
    return metrics


# ---------------------------------------------------------------------------
# Step 4: Dual-GPU Sharded Simulators Cache (GLACIER, N1A proxy, ICEBERG, tims_ft3)
# ---------------------------------------------------------------------------
def _run_sim_sharded(
    sim_name: str,
    repro_dir: Path,
    raw_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    workdir: Path,
    budget_per_gpu_s: float = 3600.0,
) -> Dict[str, Dict[str, Optional[float]]]:
    from src.pretrained_pipeline import _load_py_module

    ice_pkg = repro_dir / "casmi26-iceberg"
    gl_pkg = repro_dir / "casmi26-glacier"
    fuse = _load_py_module("ice_fuse_p3", ice_pkg / "fuse.py")
    gl_fuse = _load_py_module("gl_fuse_p3", gl_pkg / "gl_fuse.py")
    items = fuse.build_ice_input(raw_df, cands_by_mid, covered_only=True)
    items = [it for it in items if it.get("spectra")]
    if not items:
        return {}
    workdir.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count()
    devs = [f"cuda:{i}" for i in range(max(1, n_gpu))]
    shards = [items[i :: len(devs)] for i in range(len(devs))] if len(devs) > 1 and len(items) >= 2 else [items]

    def _run(idx: int, dev: str, shard: list):
        sub = workdir / f"{sim_name}_gpu{idx}"
        if sim_name == "glacier":
            return gl_fuse.run_gl(str(gl_pkg), shard, workdir=str(sub), device=dev, budget_s=budget_per_gpu_s, site="none", wheels=str(ice_pkg / "wheels"), extra_args=["--any-rdkit"])
        return fuse.run_ice(str(ice_pkg), shard, workdir=str(sub), device=dev, budget_s=budget_per_gpu_s, site="none", extra_args=["--any-rdkit"])

    out: Dict[str, Dict[str, Optional[float]]] = {}
    if len(shards) > 1:
        with ThreadPoolExecutor(max_workers=len(shards)) as ex:
            for r in ex.map(lambda a: _run(*a), [(i, d, s) for i, (d, s) in enumerate(zip(devs, shards))]):
                out.update(r)
    else:
        out.update(_run(0, devs[0], shards[0]))
    return out


def step_cache_sims(paths: dict, cache_dir: Path, log_dir: Path) -> None:
    out_path = cache_dir / "sims_e1_cache.pkl"
    if out_path.is_file():
        print(f"[Step 4] {out_path} already exists, skipping.", flush=True)
        return
    from casmi import pool as poolmod
    from src.pretrained_pipeline import _load_py_module

    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    raw_df = pd.read_parquet(cache_dir / "raw_spectra.parquet")
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    pc_cache = pickle.load(open(cache_dir / "pc106m_cache.pkl", "rb"))
    P = poolmod.Pool(str(paths["unified_work"]), load_frag=False, verbose=False)
    pool_keys = set(P.key)

    ice_fuse = _load_py_module("ice_fuse_p3", paths["repro_assets"] / "casmi26-iceberg" / "fuse.py")

    # Collect top-40 same-formula candidate union across PR#1 config and fixed config (trio + fold5 + full1_fold5)
    cands_union: Dict[str, Set[str]] = {}
    cfgs = [
        ("trio", PriorConfig(), MergeConfig(max_k=45)),
        ("trio", PriorConfig(lam_pop=0.25, w_lsyn=0.5), MergeConfig(rel_th=150.0, gentle_slots=(4, 8, 12, 16, 20, 24), max_k=45)),
        ("fold5", PriorConfig(lam_pop=0.25, w_lsyn=0.5), MergeConfig(rel_th=150.0, gentle_slots=(4, 8, 12, 16, 20, 24), max_k=45)),
    ]
    for vec_nm, pcfg, mcfg in cfgs:
        res_map = build_e1_merged_lists(queries, v1fe_cache, pc_cache, pool_keys, pc_vec_name=vec_nm, prior_cfg=pcfg, merge_cfg=mcfg)
        for sname, qmap in res_map.items():
            for qi, its in qmap.items():
                mid = queries[qi]["mid"]
                cs = ice_fuse.ice_candidates([x["smiles"] for x in its], [x["formula"] for x in its], top_n=40)
                if cs:
                    cands_union.setdefault(mid, set()).update(cs)

    cands_by_mid = {m: sorted(list(s)) for m, s in cands_union.items()}
    print(f"[Step 4] Simulator candidates collected for {len(cands_by_mid)} unique mids ({sum(len(v) for v in cands_by_mid.values()):,} pairs)", flush=True)

    sim_work = cache_dir / "_sim_work"
    log_path = log_dir / "gpu_p3_sims.csv"
    raw_n1a = build_n1a_proxy_raw_df(raw_df)
    print(f"[Step 4] N1A proxy spectra built: {len(raw_n1a)} rows across {raw_n1a['molecule_id'].nunique()} mids", flush=True)

    with GPUMonitor(log_path, interval_sec=2):
        t0 = time.time()
        gl_out = _run_sim_sharded("glacier", paths["repro_assets"], raw_df, cands_by_mid, sim_work, budget_per_gpu_s=3600.0)
        print(f"[Step 4] GLACIER finished ({len(gl_out)} mids) in {time.time() - t0:.1f}s", flush=True)
        t1 = time.time()
        gl_n1a_out = _run_sim_sharded("glacier", paths["repro_assets"], raw_n1a, cands_by_mid, sim_work / "n1a", budget_per_gpu_s=1800.0) if len(raw_n1a) else {}
        print(f"[Step 4] GLACIER-N1A finished ({len(gl_n1a_out)} mids) in {time.time() - t1:.1f}s", flush=True)
        t2 = time.time()
        ice_out = _run_sim_sharded("iceberg", paths["repro_assets"], raw_df, cands_by_mid, sim_work, budget_per_gpu_s=3600.0)
        print(f"[Step 4] ICEBERG finished ({len(ice_out)} mids) in {time.time() - t2:.1f}s", flush=True)

    summ = summarize_gpu_log(log_path)
    print(f"[Step 4] Simulator GPU Telemetry: {json.dumps(summ)}", flush=True)
    pickle.dump(dict(gl=gl_out, gl_n1a=gl_n1a_out, ice=ice_out), open(out_path, "wb"))
    _update_gpu_telemetry("phase3_e1_simulators", summ)


def _update_gpu_telemetry(name: str, summary: dict) -> None:
    p = REPO_ROOT / "results" / "gpu_telemetry_summary.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(p.read_text()) if p.is_file() else {}
    data[name] = summary
    p.write_text(json.dumps(data, indent=2) + "\n")


# ---------------------------------------------------------------------------
# Step 5: Run Trials P3-1a .. P3-1d & Persist results/phase3_trials.json
# ---------------------------------------------------------------------------
def run_trials(paths: dict, cache_dir: Path) -> None:
    from casmi import pool as poolmod
    from src.pretrained_pipeline import _load_py_module

    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    pc_cache = pickle.load(open(cache_dir / "pc106m_cache.pkl", "rb"))
    sims = pickle.load(open(cache_dir / "sims_e1_cache.pkl", "rb"))
    P = poolmod.Pool(str(paths["unified_work"]), load_frag=False, verbose=False)
    pool_keys = set(P.key)
    gl_fuse = _load_py_module("gl_fuse_p3", paths["repro_assets"] / "casmi26-glacier" / "gl_fuse.py")

    trials = {}

    # P3-1a: Exact PR #1 reproduction (unconditional pool_pop, raw_scores collision, 0.5 GL + 0.5 ICE on all)
    base_pr1 = build_e1_merged_lists(
        queries, v1fe_cache, pc_cache, pool_keys,
        mu_pool_pop=0.15, lock_pool_pop_on_lib=False, pc_vec_name="trio",
        prior_cfg=PriorConfig(lam_pop=0.25, w_lsyn=0.0),
        merge_cfg=MergeConfig(rel_th=600.0, gentle_slots=(4, 8, 12, 16, 20), max_k=45),
    )
    # Diagnose Bug #1 score collision before simulator
    n_collide, n_c1_lost, n_c2_lost = 0, 0, 0
    pr1_sim = {}
    for sname, qmap in base_pr1.items():
        pr1_sim[sname] = {}
        for qi, its in qmap.items():
            mid = queries[qi]["mid"]
            pc_sc = [it["score"] for it in its if it.get("source") == "pubchem"]
            mn_sc = [it["score"] for it in its if it.get("source") != "pubchem"]
            if pc_sc and mn_sc and max(pc_sc) > mn_sc[0] and sname == "np_hold_c2":
                n_collide += 1
            reranked = rerank_with_simulators(
                its, gl_fuse, sims["gl"].get(mid, {}), sims["ice"].get(mid, {}),
                mode="gl_ice_avg", lam_gl=0.5, lam_ice=0.5, top_n=40,
                use_rank_base_score=False, lib_max=0.0, lib_lock_tau=999.0,  # Exact PR #1 bug!
            )
            if its and reranked and its[0]["key"] == queries[qi]["key"] and reranked[0]["key"] != queries[qi]["key"]:
                if sname == "np_hold_c1": n_c1_lost += 1
                if sname == "np_hold_c2": n_c2_lost += 1
            pr1_sim[sname][qi] = reranked

    trials["P3-1a_PR1_exact_repro"] = eval_splits_dict(queries, pr1_sim)
    trials["P3-1a_PR1_exact_repro"]["diag"] = dict(np_hold_c2_raw_collision=n_collide, c1_rank1_lost_in_sim=n_c1_lost, c2_rank1_lost_in_sim=n_c2_lost)
    print(f"[Diag Bug #1/#2] np_hold_c2 PubChem raw_score > Main rank1: {n_collide}/120 | Rank1 lost in sim: c1={n_c1_lost}, c2={n_c2_lost}", flush=True)

    # P3-1b: Fix Bug #1 (monotonic rank score) + Bug #2 (lib_max >= 0.90 lock)
    fixed_lock = build_e1_merged_lists(
        queries, v1fe_cache, pc_cache, pool_keys,
        mu_pool_pop=0.15, lock_pool_pop_on_lib=True, pc_vec_name="trio",
        prior_cfg=PriorConfig(lam_pop=0.25, w_lsyn=0.0),
        merge_cfg=MergeConfig(rel_th=600.0, gentle_slots=(4, 8, 12, 16, 20), max_k=45),
    )
    p3_1b = {
        sn: {
            qi: rerank_with_simulators(
                its, gl_fuse, sims["gl"].get(queries[qi]["mid"], {}), sims["ice"].get(queries[qi]["mid"], {}),
                mode="gl_ice_avg", lam_gl=0.5, lam_ice=0.5, top_n=40,
                use_rank_base_score=True, lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90,
            )
            for qi, its in qmap.items()
        }
        for sn, qmap in fixed_lock.items()
    }
    trials["P3-1b_fix_bug1_bug2_lock"] = eval_splits_dict(queries, p3_1b)

    # P3-1c: Fix Bug #3 (rel_th, lam_pop, w_lsyn, 6 slots, z_fold5 vs z_trio vs z_full1_fold5)
    for tag, vec_nm, rel_th, lam_pop, w_lsyn, slots in [
        ("P3-1c_trio_rel150_syn05_6slots", "trio", 150.0, 0.25, 0.5, (4, 8, 12, 16, 20, 24)),
        ("P3-1c_trio_rel150_pop015_syn05_6slots", "trio", 150.0, 0.15, 0.5, (4, 8, 12, 16, 20, 24)),
        ("P3-1c_fold5_rel150_syn05_6slots", "fold5", 150.0, 0.25, 0.5, (4, 8, 12, 16, 20, 24)),
        ("P3-1c_full1fold5_rel150_syn05_6slots", "full1_fold5", 150.0, 0.25, 0.5, (4, 8, 12, 16, 20, 24)),
    ]:
        merged_c = build_e1_merged_lists(
            queries, v1fe_cache, pc_cache, pool_keys,
            mu_pool_pop=0.15, lock_pool_pop_on_lib=True, pc_vec_name=vec_nm,
            prior_cfg=PriorConfig(lam_pop=lam_pop, w_lsyn=w_lsyn),
            merge_cfg=MergeConfig(rel_th=rel_th, gentle_slots=slots, max_k=45),
        )
        sim_c = {
            sn: {
                qi: rerank_with_simulators(
                    its, gl_fuse, sims["gl"].get(queries[qi]["mid"], {}), sims["ice"].get(queries[qi]["mid"], {}),
                    mode="gl_ice_avg", lam_gl=0.5, lam_ice=0.5, top_n=40,
                    use_rank_base_score=True, lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90,
                )
                for qi, its in qmap.items()
            }
            for sn, qmap in merged_c.items()
        }
        trials[tag] = eval_splits_dict(queries, sim_c)

    # P3-1d: Simulator Routing on best P3-1c (gl_first_ice_fb, n1a, n1_challenger)
    best_c_merged = build_e1_merged_lists(
        queries, v1fe_cache, pc_cache, pool_keys,
        mu_pool_pop=0.15, lock_pool_pop_on_lib=True, pc_vec_name="trio",
        prior_cfg=PriorConfig(lam_pop=0.25, w_lsyn=0.5),
        merge_cfg=MergeConfig(rel_th=150.0, gentle_slots=(4, 8, 12, 16, 20, 24), max_k=45),
    )
    for r_mode, l_gl, l_ice in [
        ("P3-1d_gl_first_ice_fb_w05", 0.5, 0.5),
        ("P3-1d_gl_first_ice_fb_w10", 1.0, 1.0),
        ("P3-1d_n1a_w10", 1.0, 1.0),
        ("P3-1d_n1_challenger_w10", 1.0, 1.0),
    ]:
        mode_arg = r_mode.replace("P3-1d_", "").rsplit("_w", 1)[0]
        sim_d = {
            sn: {
                qi: rerank_with_simulators(
                    its, gl_fuse,
                    sims["gl"].get(queries[qi]["mid"], {}),
                    sims["ice"].get(queries[qi]["mid"], {}),
                    gl_proxy_scores=sims["gl_n1a"].get(queries[qi]["mid"], {}),
                    mode=mode_arg, lam_gl=l_gl, lam_ice=l_ice, top_n=40,
                    use_rank_base_score=True, lib_max=v1fe_cache[sn][qi]["lib_max"], lib_lock_tau=0.90,
                )
                for qi, its in qmap.items()
            }
            for sn, qmap in best_c_merged.items()
        }
        trials[r_mode] = eval_splits_dict(queries, sim_d)

    # Print clean summary table
    print("\n=== PHASE 2 (ENGINE 1 + PUBCHEM + SIMULATORS) SUMMARY ===")
    hdr = f"{'Trial':38s} | {'c1_np':>6s} | {'c2_np':>6s} | {'c3_np':>6s} | {'npl_c2':>6s} | {'ext_lg':>6s} | {'ext69':>6s} | {'LB_PRX':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for nm, m in trials.items():
        print(
            f"{nm:38s} | {m['np_hold_c1']['mrr25']:6.4f} | {m['np_hold_c2']['mrr25']:6.4f} | "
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
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cache-fps", action="store_true")
    ap.add_argument("--cache-v1fe", action="store_true")
    ap.add_argument("--v1fe-splits", type=str, default="", help="Comma-separated V1FE splits to run")
    ap.add_argument("--merge-v1fe", action="store_true")
    ap.add_argument("--cache-pubchem", action="store_true")
    ap.add_argument("--cache-sims", action="store_true")
    ap.add_argument("--run-trials", action="store_true")
    args = ap.parse_args()

    paths = load_v2_asset_paths(REPO_ROOT)
    setup_v4b_imports(paths["v4b_models"])
    cache_dir = REPO_ROOT / "work" / "v2_eval_cache"
    log_dir = REPO_ROOT / "work" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.all or args.cache_fps:
        step_cache_fps(paths, cache_dir, log_dir)
    if args.all or args.cache_v1fe:
        splits_req = [s.strip() for s in args.v1fe_splits.split(",") if s.strip()] or None
        step_cache_v1fe(paths, cache_dir, splits_to_run=splits_req)
    if args.merge_v1fe:
        step_cache_v1fe(paths, cache_dir, splits_to_run=list(DEFAULT_V1FE_SPLITS))
    if args.all or args.cache_pubchem:
        step_cache_pubchem(paths, cache_dir, log_dir)
    if args.all or args.cache_sims:
        step_cache_sims(paths, cache_dir, log_dir)
    if args.all or args.run_trials:
        run_trials(paths, cache_dir)


if __name__ == "__main__":
    main()
