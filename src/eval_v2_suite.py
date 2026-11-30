"""Leak-free 5-Panel Multi-Regime Validation Suite for Phase-3 CASMI26 optimization.

Panels:
  1. np_hold_c1 (N=120) & nplib_hold_c1 (N=100): Class-1 cross-library search (exclude_lib=q_lib)
  2. np_hold_c2 (N=120) & nplib_hold_c2 (N=100): Class-2 library-blinded in-pool (exclude_sid=sid)
  3. np_hold_c3 (N=120): Class-3 DB-dropped (exclude_sid=sid + drop true structure from E1 & E2 pools)
  4. ext_unseen_large (N~289): 100% externally unseen (zero ik14/score_key overlap with train_structs):
       - ext_unseen_np (N=69, external_delta.parquet)
       - massbank_unseen (up to N=120, MassBank harmonized)
       - fraghub_unseen (up to N=100, FragHub novel refs)
     Stratified into ext_c2 (in E1/E2 pool), ext_c3 (PubChem-only), ext_c4 (out-of-DB).
  5. timstof_np_250 (N=250): Organizer timsTOF enveda-np-examples (lib=9) in c1 and c2.
"""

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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def load_v2_asset_paths(repo_root: Optional[Path] = None) -> Dict[str, Path]:
    root = repo_root or REPO_ROOT
    p = root / "work" / "asset_paths_v2.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}; run python3 src/fetch_v2_assets.py first.")
    raw = json.loads(p.read_text())
    out = {}
    for k, v in raw.items():
        if k == "has_106m_fp_shards":
            out[k] = v
        else:
            out[k] = Path(v)
    return out


def setup_v4b_imports(v4b_dir: Path) -> None:
    for p in (str((v4b_dir / "code" / "fe_v4").resolve()), str((v4b_dir / "code").resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)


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
    """Compute MRR@25, R@1, R@5, R@25, 95% CI, and optional pool recall ceiling."""
    n = len(truth_keys)
    if n == 0:
        return {"n": 0, "mrr25": 0.0, "mrr25_ci95": [0.0, 0.0], "r1": 0.0, "r5": 0.0, "r25": 0.0}
    rrs = np.zeros(n, dtype=np.float64)
    r1 = np.zeros(n, dtype=np.float64)
    r5 = np.zeros(n, dtype=np.float64)
    r25 = np.zeros(n, dtype=np.float64)

    for i, (preds, tk) in enumerate(zip(ranked_keys_list, truth_keys)):
        seen: Set[str] = set()
        dedup: List[str] = []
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
    if pool_hit_flags is not None and len(pool_hit_flags) == n:
        out["recall_ceiling"] = round(float(np.mean(pool_hit_flags)), 4)
    return out


def compute_lb_proxy(metrics: Dict[str, dict]) -> float:
    """Composite proxy across all 4 competition regimes."""
    s = (
        0.25 * metrics.get("np_hold_c1", {}).get("mrr25", 0.0)
        + 0.30 * metrics.get("np_hold_c2", {}).get("mrr25", 0.0)
        + 0.25 * metrics.get("ext_unseen_large", {}).get("mrr25", 0.0)
        + 0.20 * metrics.get("np_hold_c3", {}).get("mrr25", 0.0)
    )
    return round(float(s), 4)


def _decode_ik14_array(arr) -> Set[str]:
    raw = np.asarray(arr)
    out: Set[str] = set()
    for x in raw:
        s = x.decode("ascii", errors="ignore").strip("\x00") if isinstance(x, (bytes, np.bytes_)) else str(x)
        if s:
            out.add(s)
    return out


def _load_e2_pool_keys(paths: dict, train_keys: Set[str]) -> Set[str]:
    keys = set(train_keys)
    cm = pickle.load(open(paths["coconut_candidates"] / "coco_meta.pkl", "rb"))
    keys.update(str(k) for k in cm["keys"])
    bm = pickle.load(open(paths["bio_structures"] / "bio_meta.pkl", "rb"))
    keys.update(str(k) for k in bm["keys"])
    pm = pickle.load(open(paths["pubchemlite"] / "pubchemlite_meta.pkl", "rb"))
    keys.update(str(k) for k in pm["keys"])
    return keys


def build_v2_suite(paths: dict, seed: int = 42, smoke_limit: int = 0) -> Tuple[List[dict], pd.DataFrame, dict]:
    """Construct and verify the 5-panel leak-free validation suite."""
    from casmi import chem
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    import importlib.util

    t0 = time.time()
    unified = paths["unified_work"]
    off = np.load(unified / "spec_off.npy", mmap_mode="r")
    mz = np.load(unified / "spec_mz.npy", mmap_mode="r")
    it = np.load(unified / "spec_it.npy", mmap_mode="r")
    meta = pd.read_parquet(unified / "spec_meta.parquet")
    split = pd.read_parquet(unified / "split.parquet")
    st = pd.read_parquet(unified / "train_structs.parquet")
    st_map = st.set_index("sid")

    # E1 pool keys (from pool_meta.parquet) & E2 pool keys
    pool_meta = pd.read_parquet(unified / "pool_meta.parquet", columns=["key"])
    e1_pool_keys: Set[str] = set(pool_meta["key"].astype(str))
    train_keys: Set[str] = set(st["key"].astype(str))
    train_iks: Set[str] = set(st["inchikey14"].astype(str))
    e2_pool_keys = _load_e2_pool_keys(paths, train_keys)

    # CandidateView for PubChem membership check
    spec_fi = importlib.util.spec_from_file_location("pc_fi_suite", str(paths["pop_prior_view"] / "fingerprint_index.py"))
    fi_mod = importlib.util.module_from_spec(spec_fi)
    spec_fi.loader.exec_module(fi_mod)
    pc_view = fi_mod.CandidateView(paths["pop_prior_view"])

    sid_arr = meta["sid"].to_numpy(dtype=np.int64)
    order = np.argsort(sid_arr, kind="mergesort")
    sid_sorted = sid_arr[order]
    starts = np.searchsorted(sid_sorted, np.arange(len(st) + 1))

    def _build_cache_panel(
        fold_name: str,
        n_sample: int,
        panel_name: str,
        force_lib: Optional[int] = None,
    ) -> List[dict]:
        rng = np.random.default_rng(seed + sum(ord(c) for c in fold_name))
        cand_sids = split.loc[split["fold"] == fold_name, "sid"].to_numpy(dtype=np.int64)
        valid_sids = [int(s) for s in cand_sids if starts[s + 1] > starts[s]]
        if smoke_limit > 0:
            chosen = np.asarray(valid_sids[: min(smoke_limit, len(valid_sids))], dtype=np.int64)
        elif len(valid_sids) > n_sample:
            chosen = rng.choice(valid_sids, size=n_sample, replace=False)
        else:
            chosen = np.asarray(valid_sids, dtype=np.int64)

        qs: List[dict] = []
        for sid in sorted(chosen.tolist()):
            row_idxs = order[starts[sid] : starts[sid + 1]]
            sub_meta = meta.iloc[row_idxs]
            if force_lib is not None and (sub_meta["lib"].to_numpy() == force_lib).any():
                q_lib = int(force_lib)
            else:
                q_lib = int(sub_meta["lib"].value_counts().index[0])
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
                    mid=f"{panel_name}_{sid}",
                    panel=panel_name,
                    sid=int(sid),
                    q_lib=q_lib,
                    key=str(st_map.loc[sid, "key"]),
                    ik14=str(st_map.loc[sid, "inchikey14"]),
                    smiles=str(st_map.loc[sid, "smiles"]),
                    target=float(st_map.loc[sid, "mass"]),
                    source_dataset="spec_cache",
                    spectra=specs,
                )
            )
        return qs

    q_np_hold = _build_cache_panel("np", 120, "np_hold")
    q_nplib_hold = _build_cache_panel("nplib", 100, "nplib_hold")
    q_timstof = _build_cache_panel("np", 250, "timstof_np_250", force_lib=9)

    # Panel 4: ext_unseen_large (100% externally unseen)
    seen_ext_keys: Set[str] = set()
    seen_ext_iks: Set[str] = set()
    q_ext: List[dict] = []

    # 4A: external_delta.parquet (69 unseen NPs)
    df_ext = pd.read_parquet(paths["np_knowledge"] / "external_reference_spectra" / "external_delta.parquet")
    df_ext = df_ext[(~df_ext["in_train_structure"]) & df_ext["adduct"].isin(chem.ADDUCTS)].copy()
    for sk, grp in df_ext.groupby("scorer_key", sort=True):
        if smoke_limit > 0 and len(q_ext) >= smoke_limit:
            break
        sk_str = str(sk)
        if sk_str in train_keys or sk_str in seen_ext_keys:
            continue
        smi0 = str(grp["smiles"].iloc[0])
        mol0 = Chem.MolFromSmiles(smi0)
        ik0 = Chem.MolToInchiKey(mol0)[:14] if mol0 is not None else sk_str
        if ik0 in train_iks:
            continue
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
                )
            )
        if specs:
            seen_ext_keys.add(sk_str)
            seen_ext_iks.add(ik0)
            q_ext.append(
                dict(
                    mid=f"ext_{sk_str}",
                    panel="ext_unseen_large",
                    subsplit="ext_unseen_np",
                    sid=-1,
                    q_lib=-1,
                    key=sk_str,
                    ik14=ik0,
                    smiles=smi0,
                    target=float(np.median(masses)),
                    source_dataset="external_delta",
                    spectra=specs,
                )
            )

    n_ext_delta = len(q_ext)

    # 4B: MassBank harmonized (up to 120 unseen)
    mb_limit = 5 if smoke_limit > 0 else 120
    mb = pd.read_parquet(paths["extlib_massbank"] / "spectra.parquet")
    mb["adduct_norm"] = mb["adduct"].replace(
        {
            "[M+HCOO]-": "[M+CH2O2-H]-",
            "[M+CH3COO]-": "[M+C2H4O2-H]-",
            "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
        }
    )
    mb["ik14"] = mb["inchikey"].astype(str).str[:14]
    mb_sub = mb[
        (~mb["ik14"].isin(train_iks | seen_ext_iks))
        & mb["adduct_norm"].isin(chem.TEST_ADDUCTS)
        & mb["exact_mass"].between(180.0, 600.0)
        & (mb["num_peaks"] >= 4)
    ].copy()
    # Deterministic shuffle of ik14 groups, prioritizing molecules present in E2 pool / PubChem
    mb_iks = sorted(mb_sub["ik14"].unique().tolist())
    rng_mb = np.random.default_rng(seed + 101)
    rng_mb.shuffle(mb_iks)
    mb_added = 0
    mb_by_ik = {k: g for k, g in mb_sub.groupby("ik14", sort=False)}
    for ik in mb_iks:
        if mb_added >= mb_limit:
            break
        grp = mb_by_ik[ik]
        smi0 = str(grp["smiles"].iloc[0])
        sk_str = chem.score_key(smi0)
        if not sk_str or sk_str in train_keys or sk_str in seen_ext_keys:
            continue
        specs, masses = [], []
        for _, r in grp.iloc[:16].iterrows():
            ad = str(r["adduct_norm"])
            prec = float(r["precursor_mz"])
            nm = float(chem.neutral_mass(np.array([prec]), np.array([ad], dtype=object))[0])
            if not np.isfinite(nm) or nm <= 0:
                continue
            # Check precursor error <= 20 ppm against exact_mass
            em = float(r["exact_mass"])
            if abs(nm - em) / max(em, 1.0) * 1e6 > 20.0:
                continue
            mz_a = np.asarray(r["mzs"], dtype=np.float64)
            it_a = np.asarray(r["intensities"], dtype=np.float64)
            if len(mz_a) < 3 or it_a.max() <= 0:
                continue
            it_a = it_a / it_a.max()
            masses.append(nm)
            pol = 1 if str(r["ion_mode"]).upper().startswith("POS") else -1
            specs.append(
                dict(
                    mz=mz_a,
                    it=it_a,
                    mode=pol,
                    adduct=ad,
                    prec=prec,
                    ce=np.nan,
                    ce_n=1,
                    instrument=str(r["instrument_type"]) if pd.notna(r["instrument_type"]) else "QTOF",
                )
            )
        if specs:
            seen_ext_keys.add(sk_str)
            seen_ext_iks.add(ik)
            q_ext.append(
                dict(
                    mid=f"mb_{sk_str}",
                    panel="ext_unseen_large",
                    subsplit="massbank_unseen",
                    sid=-1,
                    q_lib=-1,
                    key=sk_str,
                    ik14=ik,
                    smiles=smi0,
                    target=float(np.median(masses)),
                    source_dataset="massbank",
                    spectra=specs,
                )
            )
            mb_added += 1

    # 4C: FragHub novel refs (up to 100 unseen, verified [M+H]+ / [M-H]- <= 10 ppm)
    fh_limit = 5 if smoke_limit > 0 else 100
    fh_meta = pd.read_parquet(paths["fraghub_novel"] / "meta.parquet")
    fh_peaks = np.load(paths["fraghub_novel"] / "peaks.npz")
    fh_mz, fh_it, fh_off = fh_peaks["flat_mz"], fh_peaks["flat_it"], fh_peaks["offsets"]
    fh_meta["row_idx"] = np.arange(len(fh_meta), dtype=np.int64)
    fh_mask = (
        (~fh_meta["inchikey14"].astype(str).isin(train_iks | seen_ext_iks))
        & (fh_meta["npeaks"] >= 4)
        & fh_meta["precursor_mz"].between(180.0, 600.0)
    )
    fh_sub = fh_meta[fh_mask]
    fh_iks = sorted(fh_sub["inchikey14"].astype(str).unique().tolist())
    rng_fh = np.random.default_rng(seed + 202)
    sample_pool_iks = rng_fh.choice(fh_iks, size=min(2500, len(fh_iks)), replace=False).tolist()
    fh_sub_samp = fh_sub[fh_sub["inchikey14"].astype(str).isin(set(sample_pool_iks))]
    fh_by_ik = {k: g for k, g in fh_sub_samp.groupby("inchikey14", sort=False)}

    fh_pool_cands, fh_other_cands = [], []
    proton = 1.00727645217
    for ik in sample_pool_iks:
        if len(fh_pool_cands) >= fh_limit and len(fh_other_cands) >= fh_limit:
            break
        grp = fh_by_ik.get(ik)
        if grp is None:
            continue
        smi0 = str(grp["smiles"].iloc[0])
        mol0 = Chem.MolFromSmiles(smi0)
        if mol0 is None:
            continue
        em = float(Descriptors.ExactMolWt(mol0))
        if not (180.0 <= em <= 600.0):
            continue
        sk_str = chem.score_key(smi0)
        if not sk_str or sk_str in train_keys or sk_str in seen_ext_keys:
            continue
        specs, masses = [], []
        for _, r in grp.iloc[:16].iterrows():
            pol = 1 if str(r["ionmode"]).lower().startswith("pos") else -1
            ad = "[M+H]+" if pol > 0 else "[M-H]-"
            prec = float(r["precursor_mz"])
            exp_prec = em + (proton if pol > 0 else -proton)
            if abs(prec - exp_prec) / exp_prec * 1e6 > 10.0:
                continue
            ridx = int(r["row_idx"])
            a, b = int(fh_off[ridx]), int(fh_off[ridx + 1])
            if b - a < 4:
                continue
            mz_a = np.asarray(fh_mz[a:b], dtype=np.float64)
            it_a = np.asarray(fh_it[a:b], dtype=np.float64)
            if it_a.max() <= 0:
                continue
            it_a = it_a / it_a.max()
            masses.append(em)
            specs.append(
                dict(
                    mz=mz_a,
                    it=it_a,
                    mode=pol,
                    adduct=ad,
                    prec=prec,
                    ce=np.nan,
                    ce_n=1,
                    instrument="QTOF",
                )
            )
        if not specs:
            continue
        q_item = dict(
            mid=f"fh_{sk_str}",
            panel="ext_unseen_large",
            subsplit="fraghub_unseen",
            sid=-1,
            q_lib=-1,
            key=sk_str,
            ik14=ik,
            smiles=smi0,
            target=float(np.median(masses)),
            source_dataset="fraghub",
            spectra=specs,
        )
        if (sk_str in e1_pool_keys or sk_str in e2_pool_keys) and len(fh_pool_cands) < fh_limit // 2:
            fh_pool_cands.append(q_item)
        elif len(fh_other_cands) < fh_limit:
            fh_other_cands.append(q_item)

    fh_chosen = (fh_pool_cands + fh_other_cands)[:fh_limit]
    for q_item in fh_chosen:
        if q_item["key"] not in seen_ext_keys:
            seen_ext_keys.add(q_item["key"])
            seen_ext_iks.add(q_item["ik14"])
            q_ext.append(q_item)

    # Zero-leakage assertion on ext_unseen_large
    ext_keys_set = {q["key"] for q in q_ext}
    ext_iks_set = {q["ik14"] for q in q_ext}
    assert len(ext_keys_set & train_keys) == 0, f"LEAKAGE: {len(ext_keys_set & train_keys)} ext keys in train!"
    assert len(ext_iks_set & train_iks) == 0, f"LEAKAGE: {len(ext_iks_set & train_iks)} ext ik14s in train!"

    # Compute exact pool membership flags on ext_unseen_large
    for q in q_ext:
        sk, ik, tgt = q["key"], q["ik14"], q["target"]
        q["in_e1_pool"] = bool(sk in e1_pool_keys)
        q["in_e2_pool"] = bool(sk in e2_pool_keys)
        hits = pc_view.window(tgt, ppm=10.0, fields=("ik14",), smiles=False)
        pc_iks = _decode_ik14_array(hits["ik14"].filled(b"")) if len(hits["mass"]) else set()
        q["in_pubchem"] = bool((ik in pc_iks) or (sk in pc_iks))
        if q["in_e1_pool"] or q["in_e2_pool"]:
            q["ext_regime"] = "ext_c2"
        elif q["in_pubchem"]:
            q["ext_regime"] = "ext_c3"
        else:
            q["ext_regime"] = "ext_c4"

    # Build deduplicated unique queries list with panel membership tags
    # Note: np_hold, nplib_hold, timstof_np_250, ext_unseen_large are mutually non-overlapping by mid!
    all_queries = q_np_hold + q_nplib_hold + q_timstof + q_ext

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
                    collision_energy_ev=[float(s["ce"])] if np.isfinite(s["ce"]) else None,
                )
            )
    raw_df = pd.DataFrame(raw_rows)

    summary = dict(
        elapsed_s=round(time.time() - t0, 2),
        counts={
            "np_hold": len(q_np_hold),
            "nplib_hold": len(q_nplib_hold),
            "timstof_np_250": len(q_timstof),
            "ext_unseen_large": len(q_ext),
            "ext_unseen_np": n_ext_delta,
            "massbank_unseen": sum(1 for q in q_ext if q["source_dataset"] == "massbank"),
            "fraghub_unseen": sum(1 for q in q_ext if q["source_dataset"] == "fraghub"),
            "ext_in_e1_pool": sum(1 for q in q_ext if q["in_e1_pool"]),
            "ext_in_e2_pool": sum(1 for q in q_ext if q["in_e2_pool"]),
            "ext_in_pubchem": sum(1 for q in q_ext if q["in_pubchem"]),
            "ext_c2": sum(1 for q in q_ext if q["ext_regime"] == "ext_c2"),
            "ext_c3": sum(1 for q in q_ext if q["ext_regime"] == "ext_c3"),
            "ext_c4": sum(1 for q in q_ext if q["ext_regime"] == "ext_c4"),
            "total_queries": len(all_queries),
            "total_spectra": len(raw_df),
        },
        zero_overlap_verified=True,
    )
    return all_queries, raw_df, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 10-query smoke check without overwriting full cache")
    ap.add_argument("--build", action="store_true", help="Build and cache full 5-panel suite in work/v2_eval_cache")
    args = ap.parse_args()

    paths = load_v2_asset_paths(REPO_ROOT)
    setup_v4b_imports(paths["v4b_models"])

    if args.smoke:
        qs, raw_df, summ = build_v2_suite(paths, seed=42, smoke_limit=5)
        print("=== SMOKE TEST PASSED ===")
        print(json.dumps(summ, indent=2))
        return

    if args.build:
        cache_dir = REPO_ROOT / "work" / "v2_eval_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        qs, raw_df, summ = build_v2_suite(paths, seed=42, smoke_limit=0)
        with open(cache_dir / "queries.pkl", "wb") as f:
            pickle.dump(qs, f)
        raw_df.to_parquet(cache_dir / "raw_spectra.parquet", index=False)
        (cache_dir / "suite_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
        print("=== FULL 5-PANEL SUITE BUILT ===")
        print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
