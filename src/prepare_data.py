"""Identity-disjoint 5-fold splitting, molecule featurization, and fast binary peak caching."""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedKFold

from src.chemistry import (
    FP_PACKED_BYTES,
    N_DESC,
    adduct_to_id,
    compute_descriptors,
    compute_multi_fp_packed,
    compute_nl_smarts_flags,
    precursor_to_neutral_mass,
    smiles_to_mol,
)

COMP_DIR = Path("/kaggle/working/casmi26_data/competition")
CACHE_DIR = Path("/kaggle/working/casmi26_work/cache")
MAX_PEAKS = 96
SEED = 42

TEST_ADDUCTS = {
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+Cl]-",
}


def _mol_worker(smiles: str) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray, float]:
    mol = smiles_to_mol(smiles)
    if mol is None:
        return (
            False,
            np.zeros(FP_PACKED_BYTES, dtype=np.uint8),
            np.zeros(N_DESC, dtype=np.float32),
            np.zeros(12, dtype=np.uint8),
            0.0,
        )
    fp = compute_multi_fp_packed(mol)
    desc = compute_descriptors(mol)
    nl = compute_nl_smarts_flags(mol)
    return True, fp, desc, nl, float(desc[0])


def _extract_top_k_peaks(
    mzs_col: List, ints_col: List, max_k: int = MAX_PEAKS
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(mzs_col)
    out_mz = np.zeros((n, max_k), dtype=np.float32)
    out_int = np.zeros((n, max_k), dtype=np.float16)
    out_npeaks = np.zeros(n, dtype=np.int16)

    for i in range(n):
        mzs = mzs_col[i]
        ints = ints_col[i]
        if mzs is None or ints is None or len(mzs) == 0:
            continue
        mz_arr = np.asarray(mzs, dtype=np.float32)
        in_arr = np.asarray(ints, dtype=np.float32)
        mask = (mz_arr > 0.0) & (mz_arr < 2500.0) & (in_arr > 0.0)
        if not np.any(mask):
            continue
        mz_arr = mz_arr[mask]
        in_arr = in_arr[mask]
        max_in = float(np.max(in_arr))
        if max_in <= 0.0:
            continue
        in_arr = in_arr / max_in

        k = len(mz_arr)
        out_npeaks[i] = min(k, 32767)
        if k > max_k:
            idx = np.argpartition(in_arr, -max_k)[-max_k:]
            idx = idx[np.argsort(-in_arr[idx])]
            mz_arr = mz_arr[idx]
            in_arr = in_arr[idx]
            k = max_k
        else:
            order = np.argsort(-in_arr)
            mz_arr = mz_arr[order]
            in_arr = in_arr[order]
        out_mz[i, :k] = mz_arr
        out_int[i, :k] = in_arr.astype(np.float16)

    return out_mz, out_int, out_npeaks


def build_mol_table_and_folds() -> Tuple[pd.DataFrame, Dict[str, int]]:
    t0 = time.time()
    print("[1/4] Building unique molecule table & identity-disjoint 5-fold split...")
    tr = pl.read_parquet(
        COMP_DIR / "train.parquet",
        columns=["inchikey14", "normalized_smiles", "ingest_lib", "precursor_mz"],
    )
    mol_df = (
        tr.group_by("inchikey14")
        .agg(
            pl.col("normalized_smiles").first().alias("smiles"),
            pl.col("ingest_lib").first().alias("ingest_lib"),
            pl.col("precursor_mz").median().alias("med_pmz"),
            pl.len().alias("n_spectra"),
        )
        .sort("inchikey14")
        .to_pandas()
    )
    n_mols = len(mol_df)
    mol_df["mol_idx"] = np.arange(n_mols, dtype=np.int32)

    # Stratify by (ingest_lib, mass_decile, multi_spec)
    mass_dec = pd.qcut(mol_df["med_pmz"].clip(50, 1500), q=10, labels=False, duplicates="drop")
    multi_flag = (mol_df["n_spectra"] > 1).astype(int)
    strata = mol_df["ingest_lib"].astype(str) + "_" + mass_dec.astype(str) + "_" + multi_flag.astype(str)
    vc = strata.value_counts()
    rare = set(vc[vc < 5].index)
    strata = strata.where(~strata.isin(rare), "RARE_STRATA")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = np.zeros(n_mols, dtype=np.int8)
    for fold_id, (_, val_idx) in enumerate(skf.split(np.zeros(n_mols), strata)):
        folds[val_idx] = fold_id
    mol_df["fold"] = folds

    print(f"Unique molecules: {n_mols:,}, fold counts: {np.bincount(folds).tolist()}")
    print(f"[2/4] Featurizing {n_mols:,} unique molecules across 4 CPU workers...")
    smiles_list = mol_df["smiles"].tolist()
    fps_packed = np.zeros((n_mols, FP_PACKED_BYTES), dtype=np.uint8)
    descs = np.zeros((n_mols, N_DESC), dtype=np.float32)
    nls = np.zeros((n_mols, 12), dtype=np.uint8)
    exact_masses = np.zeros(n_mols, dtype=np.float64)
    valid_mask = np.zeros(n_mols, dtype=bool)

    with mp.Pool(processes=4) as pool:
        for i, res in enumerate(pool.imap(_mol_worker, smiles_list, chunksize=512)):
            ok, fp, desc, nl, mw = res
            valid_mask[i] = ok
            fps_packed[i] = fp
            descs[i] = desc
            nls[i] = nl
            exact_masses[i] = mw
            if (i + 1) % 50000 == 0:
                print(f"  Featurized {i + 1:,}/{n_mols:,} ({time.time() - t0:.1f}s)")

    mol_df["exact_mass"] = exact_masses
    mol_df["valid_mol"] = valid_mask
    print(f"Valid RDKit molecules: {valid_mask.sum():,}/{n_mols:,}")

    # Compute descriptor normalization stats strictly on folds 1..4 (no Fold 0 leakage)
    train_mol_mask = (folds != 0) & valid_mask
    desc_mean = descs[train_mol_mask].mean(axis=0)
    desc_std = np.maximum(descs[train_mol_mask].std(axis=0), 1e-4)

    np.save(CACHE_DIR / "mol_fps_packed.npy", fps_packed)
    np.save(CACHE_DIR / "mol_desc.npy", descs)
    np.save(CACHE_DIR / "mol_nl.npy", nls)
    np.savez(CACHE_DIR / "desc_stats.npz", mean=desc_mean, std=desc_std)
    mol_df.to_parquet(CACHE_DIR / "mol_table.parquet", index=False)

    ik_to_idx = dict(zip(mol_df["inchikey14"], mol_df["mol_idx"]))
    print(f"Molecule table & features saved in {time.time() - t0:.1f}s")
    return mol_df, ik_to_idx


def cache_train_spectra(mol_df: pd.DataFrame, ik_to_idx: Dict[str, int]) -> pd.DataFrame:
    t0 = time.time()
    print("[3/4] Caching 2.54M training spectra row-group by row-group...")
    pf = pq.ParquetFile(COMP_DIR / "train.parquet")
    n_rows = pf.metadata.num_rows

    peak_mz = np.lib.format.open_memmap(
        CACHE_DIR / "train_peak_mz.npy", mode="w+", dtype=np.float32, shape=(n_rows, MAX_PEAKS)
    )
    peak_int = np.lib.format.open_memmap(
        CACHE_DIR / "train_peak_int.npy", mode="w+", dtype=np.float16, shape=(n_rows, MAX_PEAKS)
    )

    mol_idx_arr = np.zeros(n_rows, dtype=np.int32)
    fold_arr = np.zeros(n_rows, dtype=np.int8)
    pmz_arr = np.zeros(n_rows, dtype=np.float32)
    nmass_arr = np.zeros(n_rows, dtype=np.float64)
    adduct_id_arr = np.zeros(n_rows, dtype=np.int16)
    polarity_arr = np.zeros(n_rows, dtype=np.int8)
    ce_arr = np.zeros(n_rows, dtype=np.float32)
    npeaks_arr = np.zeros(n_rows, dtype=np.int16)
    timstof_arr = np.zeros(n_rows, dtype=np.int8)

    mol_folds = mol_df["fold"].to_numpy()
    mol_masses = mol_df["exact_mass"].to_numpy()
    adduct_str_list: List[str] = []
    lib_str_list: List[str] = []

    cols_to_read = [
        "inchikey14",
        "ingest_lib",
        "ionization_mode",
        "instrument_type",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]

    offset = 0
    for rg_idx in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=cols_to_read)
        k = tbl.num_rows
        iks = tbl["inchikey14"].to_pylist()
        libs = tbl["ingest_lib"].to_pylist()
        modes = tbl["ionization_mode"].to_pylist()
        insts = tbl["instrument_type"].to_pylist()
        adds = tbl["adduct"].to_pylist()
        pmzs = tbl["precursor_mz"].to_numpy(zero_copy_only=False).astype(np.float32)
        mzs_col = tbl["ms2_mzs"].to_pylist()
        ints_col = tbl["ms2_normalized_intensities"].to_pylist()
        ces = tbl["collision_energy_ev"].to_pylist()

        sub_mz, sub_int, sub_np = _extract_top_k_peaks(mzs_col, ints_col, MAX_PEAKS)
        peak_mz[offset : offset + k] = sub_mz
        peak_int[offset : offset + k] = sub_int
        npeaks_arr[offset : offset + k] = sub_np
        pmz_arr[offset : offset + k] = pmzs

        for j in range(k):
            midx = ik_to_idx[iks[j]]
            mol_idx_arr[offset + j] = midx
            fold_arr[offset + j] = mol_folds[midx]
            add_s = str(adds[j]) if adds[j] is not None else ""
            adduct_str_list.append(add_s)
            lib_str_list.append(str(libs[j]))
            adduct_id_arr[offset + j] = adduct_to_id(add_s)
            nm = precursor_to_neutral_mass(float(pmzs[j]), add_s)
            nmass_arr[offset + j] = nm if (nm is not None and nm > 10.0) else mol_masses[midx]
            polarity_arr[offset + j] = 1 if str(modes[j]).lower() == "positive" else 0
            timstof_arr[offset + j] = 1 if str(insts[j]) == "timsTOF" else 0
            ce_val = ces[j]
            if ce_val and len(ce_val) > 0:
                ce_arr[offset + j] = float(np.mean(ce_val))
            else:
                ce_arr[offset + j] = -1.0

        offset += k
        if (rg_idx + 1) % 5 == 0 or rg_idx == pf.metadata.num_row_groups - 1:
            print(f"  Processed RG {rg_idx + 1}/{pf.metadata.num_row_groups} ({offset:,}/{n_rows:,}, {time.time() - t0:.1f}s)")

    peak_mz.flush()
    peak_int.flush()

    meta_df = pd.DataFrame(
        {
            "spec_idx": np.arange(n_rows, dtype=np.int32),
            "mol_idx": mol_idx_arr,
            "fold": fold_arr,
            "precursor_mz": pmz_arr,
            "neutral_mass": nmass_arr,
            "adduct_id": adduct_id_arr,
            "adduct": adduct_str_list,
            "polarity": polarity_arr,
            "collision_energy": ce_arr,
            "n_peaks": npeaks_arr,
            "is_timstof": timstof_arr,
            "ingest_lib": lib_str_list,
        }
    )
    meta_df.to_parquet(CACHE_DIR / "train_meta.parquet", index=False)
    print(f"Cached all {n_rows:,} training spectra in {time.time() - t0:.1f}s")
    return meta_df


def cache_test_spectra() -> pd.DataFrame:
    print("[4/4] Caching test.parquet spectra & building test-matched Fold 0 Val Panel...")
    test_tbl = pq.read_table(COMP_DIR / "test.parquet")
    n = test_tbl.num_rows
    mzs_col = test_tbl["ms2_mzs"].to_pylist()
    ints_col = test_tbl["ms2_normalized_intensities"].to_pylist()
    sub_mz, sub_int, sub_np = _extract_top_k_peaks(mzs_col, ints_col, MAX_PEAKS)

    np.save(CACHE_DIR / "test_peak_mz.npy", sub_mz)
    np.save(CACHE_DIR / "test_peak_int.npy", sub_int)

    adds = test_tbl["adduct"].to_pylist()
    modes = test_tbl["ionization_mode"].to_pylist()
    pmzs = test_tbl["precursor_mz"].to_numpy(zero_copy_only=False).astype(np.float32)
    ces = test_tbl["collision_energy_ev"].to_pylist()

    nmass = np.zeros(n, dtype=np.float64)
    add_ids = np.zeros(n, dtype=np.int16)
    pols = np.zeros(n, dtype=np.int8)
    ce_arr = np.zeros(n, dtype=np.float32)
    for i in range(n):
        add_s = str(adds[i])
        add_ids[i] = adduct_to_id(add_s)
        nm = precursor_to_neutral_mass(float(pmzs[i]), add_s)
        nmass[i] = nm if nm is not None else float(pmzs[i]) - 1.007276
        pols[i] = 1 if str(modes[i]).lower() == "positive" else 0
        ce_arr[i] = float(np.mean(ces[i])) if ces[i] else -1.0

    test_meta = pd.DataFrame(
        {
            "spec_idx": np.arange(n, dtype=np.int32),
            "molecule_id": test_tbl["molecule_id"].to_pylist(),
            "spectrum_id": test_tbl["spectrum_id"].to_pylist(),
            "precursor_mz": pmzs,
            "neutral_mass": nmass,
            "adduct_id": add_ids,
            "adduct": adds,
            "polarity": pols,
            "collision_energy": ce_arr,
            "n_peaks": sub_np,
        }
    )
    test_meta.to_parquet(CACHE_DIR / "test_meta.parquet", index=False)
    return test_meta


def build_val_panel(mol_df: pd.DataFrame, train_meta: pd.DataFrame) -> None:
    """Select a fixed, leak-free 5,000-molecule Validation Panel from Fold 0 matching test profile."""
    rng = np.random.default_rng(SEED)
    f0 = train_meta[
        (train_meta["fold"] == 0)
        & (train_meta["adduct"].isin(TEST_ADDUCTS))
        & (train_meta["neutral_mass"] >= 180.0)
        & (train_meta["neutral_mass"] <= 520.0)
        & (train_meta["n_peaks"] >= 4)
    ].copy()

    # Merge valid_mol & inchikey14
    valid_mols = set(mol_df.loc[mol_df["valid_mol"], "mol_idx"].tolist())
    f0 = f0[f0["mol_idx"].isin(valid_mols)]

    mol_stats = (
        f0.groupby("mol_idx")
        .agg(
            n_spec=("spec_idx", "count"),
            has_timstof=("is_timstof", "max"),
            ingest_lib=("ingest_lib", "first"),
        )
        .reset_index()
    )
    # Include all Fold-0 enveda-np-examples + natural product heavy libraries + enveda-180 stratified to 5000 mols
    np_libs = {"enveda-np-examples", "pluskal_ms2", "gnps", "massbank", "mona", "riken", "msdial", "drug_plus"}
    np_mols = mol_stats[mol_stats["ingest_lib"].isin(np_libs)]
    synth_mols = mol_stats[~mol_stats["ingest_lib"].isin(np_libs)]

    n_np = min(2500, len(np_mols))
    n_synth = min(5000 - n_np, len(synth_mols))
    sel_np = rng.choice(np_mols["mol_idx"].to_numpy(), size=n_np, replace=False)
    sel_synth = rng.choice(synth_mols["mol_idx"].to_numpy(), size=n_synth, replace=False)
    sel_mols = np.sort(np.concatenate([sel_np, sel_synth]))
    sel_set = set(sel_mols.tolist())

    f0_sel = f0[f0["mol_idx"].isin(sel_set)].copy()
    # Cap spectra per molecule at 9 (matching test max=9) deterministically
    kept_indices: List[int] = []
    for midx, grp in f0_sel.groupby("mol_idx"):
        idxs = grp["spec_idx"].to_numpy()
        if len(idxs) > 9:
            idxs = np.sort(rng.choice(idxs, size=9, replace=False))
        kept_indices.extend(idxs.tolist())

    val_meta = train_meta.iloc[kept_indices].copy().reset_index(drop=True)
    ik_map = dict(zip(mol_df["mol_idx"], mol_df["inchikey14"]))
    smi_map = dict(zip(mol_df["mol_idx"], mol_df["smiles"]))
    mass_map = dict(zip(mol_df["mol_idx"], mol_df["exact_mass"]))
    val_meta["molecule_id"] = [f"val_{m}" for m in val_meta["mol_idx"]]
    val_meta["true_ik14"] = [ik_map[m] for m in val_meta["mol_idx"]]
    val_meta["true_smiles"] = [smi_map[m] for m in val_meta["mol_idx"]]
    val_meta["true_exact_mass"] = [mass_map[m] for m in val_meta["mol_idx"]]
    val_meta["is_np_lib"] = val_meta["ingest_lib"].isin(np_libs).astype(np.int8)

    val_meta.to_parquet(CACHE_DIR / "val_panel_meta.parquet", index=False)
    summary = {
        "n_val_molecules": int(val_meta["mol_idx"].nunique()),
        "n_val_spectra": int(len(val_meta)),
        "n_np_lib_molecules": int(val_meta[val_meta["is_np_lib"] == 1]["mol_idx"].nunique()),
        "n_synth_molecules": int(val_meta[val_meta["is_np_lib"] == 0]["mol_idx"].nunique()),
        "mean_spectra_per_mol": round(float(len(val_meta) / max(1, val_meta["mol_idx"].nunique())), 2),
        "pos_frac": round(float(val_meta["polarity"].mean()), 4),
    }
    print("Val Panel summary:", json.dumps(summary))


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mol_df, ik_to_idx = build_mol_table_and_folds()
    train_meta = cache_train_spectra(mol_df, ik_to_idx)
    cache_test_spectra()
    build_val_panel(mol_df, train_meta)
    print("Phase 1 prepare_data.py COMPLETE.")


if __name__ == "__main__":
    main()
