"""Fast Exploratory Data Analysis for Enveda CASMI 2026 using Polars + PyArrow."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

COMP_DIR = Path("/kaggle/working/casmi26_data/competition")
COCO_DIR = Path("/kaggle/working/casmi26_data/coconut")
NP_DIR = Path("/kaggle/working/casmi26_data/np_table")
PUBCHEM_DIR = Path("/kaggle/working/casmi26_data/pubchem")
OUT_JSON = Path("/root/enveda-casmi-2026/results/eda_summary.json")


def safe_json(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe_json(v) for v in obj]
    return obj


def describe_parquet_meta(path: Path) -> Dict[str, Any]:
    pf = pq.ParquetFile(path)
    return {
        "path": str(path),
        "num_rows": pf.metadata.num_rows,
        "num_row_groups": pf.metadata.num_row_groups,
        "columns": [{"name": f.name, "type": str(f.type)} for f in pf.schema_arrow],
    }


def main() -> None:
    t0 = time.time()
    summary: Dict[str, Any] = {}

    train_path = COMP_DIR / "train.parquet"
    test_path = COMP_DIR / "test.parquet"
    sub_path = COMP_DIR / "sample_submission.csv"
    coco_path = COCO_DIR / "coco_candidates.parquet"

    summary["train_schema"] = describe_parquet_meta(train_path)
    summary["test_schema"] = describe_parquet_meta(test_path)
    summary["coco_schema"] = describe_parquet_meta(coco_path)

    sub_df = pd.read_csv(sub_path)
    summary["sample_submission"] = {
        "rows": len(sub_df),
        "columns": list(sub_df.columns),
        "head": sub_df.head(3).to_dict(orient="records"),
    }

    # Test dataframe
    test_df = pl.read_parquet(test_path)
    summary["test_nulls"] = {c: int(test_df[c].null_count()) for c in test_df.columns}
    summary["test_stats"] = {
        "n_spectra": test_df.height,
        "n_unique_molecules": int(test_df["molecule_id"].n_unique()),
        "adduct_counts": dict(test_df["adduct"].value_counts().sort("count", descending=True).iter_rows()),
        "ionization_mode_counts": dict(test_df["ionization_mode"].value_counts().iter_rows()),
        "instrument_type_counts": dict(test_df["instrument_type"].value_counts().iter_rows()),
        "precursor_mz_stats": {
            "min": float(test_df["precursor_mz"].min()),
            "p5": float(test_df["precursor_mz"].quantile(0.05)),
            "median": float(test_df["precursor_mz"].median()),
            "mean": float(test_df["precursor_mz"].mean()),
            "p95": float(test_df["precursor_mz"].quantile(0.95)),
            "max": float(test_df["precursor_mz"].max()),
        },
        "collision_energy_ev_stats": {
            "dtype": str(test_df["collision_energy_ev"].dtype),
            "nulls": int(test_df["collision_energy_ev"].null_count()),
            "mean_list_mean": float(test_df["collision_energy_ev"].list.mean().mean()),
            "median_list_mean": float(test_df["collision_energy_ev"].list.mean().median()),
            "sample": test_df["collision_energy_ev"].head(5).to_list(),
        },
        "spectra_per_molecule": {
            "min": int(test_df.group_by("molecule_id").len()["len"].min()),
            "median": float(test_df.group_by("molecule_id").len()["len"].median()),
            "mean": float(test_df.group_by("molecule_id").len()["len"].mean()),
            "p90": float(test_df.group_by("molecule_id").len()["len"].quantile(0.90)),
            "max": int(test_df.group_by("molecule_id").len()["len"].max()),
            "frac_multi": float((test_df.group_by("molecule_id").len()["len"] > 1).mean()),
        },
        "peak_len_stats": {
            "min": int(test_df["ms2_mzs"].list.len().min()),
            "median": float(test_df["ms2_mzs"].list.len().median()),
            "mean": float(test_df["ms2_mzs"].list.len().mean()),
            "p90": float(test_df["ms2_mzs"].list.len().quantile(0.90)),
            "p99": float(test_df["ms2_mzs"].list.len().quantile(0.99)),
            "max": int(test_df["ms2_mzs"].list.len().max()),
        },
    }

    # Train scalar columns via Polars (fast!)
    scalar_cols = [
        "ingest_lib", "normalized_smiles", "inchikey", "inchikey14",
        "molecular_formula", "ionization_mode", "instrument_type",
        "adduct", "adduct_orig", "precursor_mz", "precursor_error_ppm",
        "num_peaks", "base_peak_intensity", "collision_energy_ev",
    ]
    print("Reading train scalar columns with Polars...")
    tr = pl.read_parquet(train_path, columns=scalar_cols)
    summary["train_nulls"] = {c: int(tr[c].null_count()) for c in tr.columns}
    mol_cnts = tr.group_by("inchikey14").len()["len"]
    summary["train_stats"] = {
        "n_spectra": tr.height,
        "n_unique_inchikey14": int(tr["inchikey14"].n_unique()),
        "n_unique_smiles": int(tr["normalized_smiles"].n_unique()),
        "ingest_lib_counts": dict(tr["ingest_lib"].value_counts().sort("count", descending=True).iter_rows()),
        "adduct_counts_top20": dict(tr["adduct"].value_counts().sort("count", descending=True).head(20).iter_rows()),
        "ionization_mode_counts": dict(tr["ionization_mode"].value_counts().iter_rows()),
        "instrument_type_counts": dict(tr["instrument_type"].value_counts().sort("count", descending=True).iter_rows()),
        "precursor_mz_stats": {
            "min": float(tr["precursor_mz"].min()),
            "p5": float(tr["precursor_mz"].quantile(0.05)),
            "median": float(tr["precursor_mz"].median()),
            "mean": float(tr["precursor_mz"].mean()),
            "p95": float(tr["precursor_mz"].quantile(0.95)),
            "max": float(tr["precursor_mz"].max()),
        },
        "precursor_error_ppm_stats": {
            "nulls": int(tr["precursor_error_ppm"].null_count()),
            "p1": float(tr["precursor_error_ppm"].quantile(0.01)),
            "p5": float(tr["precursor_error_ppm"].quantile(0.05)),
            "median": float(tr["precursor_error_ppm"].median()),
            "mean": float(tr["precursor_error_ppm"].mean()),
            "p95": float(tr["precursor_error_ppm"].quantile(0.95)),
            "p99": float(tr["precursor_error_ppm"].quantile(0.99)),
        },
        "collision_energy_ev_stats": {
            "dtype": str(tr["collision_energy_ev"].dtype),
            "nulls": int(tr["collision_energy_ev"].null_count()),
            "mean_list_mean": float(tr["collision_energy_ev"].list.mean().mean()) if "list" in str(tr["collision_energy_ev"].dtype).lower() else float(tr["collision_energy_ev"].mean()),
            "median_list_mean": float(tr["collision_energy_ev"].list.mean().median()) if "list" in str(tr["collision_energy_ev"].dtype).lower() else float(tr["collision_energy_ev"].median()),
            "sample": tr["collision_energy_ev"].head(5).to_list(),
        },
        "num_peaks_stats": {
            "min": int(tr["num_peaks"].min()),
            "median": float(tr["num_peaks"].median()),
            "mean": float(tr["num_peaks"].mean()),
            "p90": float(tr["num_peaks"].quantile(0.90)),
            "p99": float(tr["num_peaks"].quantile(0.99)),
            "max": int(tr["num_peaks"].max()),
        },
        "spectra_per_inchikey14": {
            "min": int(mol_cnts.min()),
            "median": float(mol_cnts.median()),
            "mean": float(mol_cnts.mean()),
            "p90": float(mol_cnts.quantile(0.90)),
            "max": int(mol_cnts.max()),
            "frac_multi": float((mol_cnts > 1).mean()),
        },
    }

    # Exact mass error audit on 20k sample across adducts
    sample_pd = tr.sample(n=min(30000, tr.height), seed=42).select(
        ["normalized_smiles", "adduct", "precursor_mz", "precursor_error_ppm"]
    ).to_pandas()
    adduct_deltas = {}
    for add, grp in sample_pd.groupby("adduct", dropna=False):
        if len(grp) < 10:
            continue
        diffs = []
        for smi, pmz in zip(grp["normalized_smiles"].head(400), grp["precursor_mz"].head(400)):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is not None and pd.notna(pmz):
                mw = Descriptors.ExactMolWt(mol)
                diffs.append(float(pmz) - mw)
        if diffs:
            arr = np.asarray(diffs)
            adduct_deltas[str(add)] = {
                "count_in_30k": int(len(grp)),
                "median_pmz_minus_exactmw": round(float(np.median(arr)), 6),
                "iqr_da": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 6),
            }
    summary["adduct_mass_audit"] = adduct_deltas

    # External datasets overlap
    coco_df = pl.read_parquet(coco_path)
    np_df = pl.read_parquet(NP_DIR / "natural_products.parquet")
    tr_iks = set(tr["inchikey14"].drop_nulls().unique().to_list())
    coco_iks = set(coco_df["inchikey14"].drop_nulls().unique().to_list())
    np_ik_col = next((c for c in ["inchikey14", "ik14", "metric_ik14"] if c in np_df.columns), None)
    np_iks = set(np_df[np_ik_col].drop_nulls().unique().to_list()) if np_ik_col else set()

    coco_mass = np.load(COCO_DIR / "coco_mass.npy", mmap_mode="r")
    coco_fp = np.load(COCO_DIR / "coco_fp.npy", mmap_mode="r")
    pc_mass = np.load(PUBCHEM_DIR / "pc_mass.npy", mmap_mode="r")
    pc_off = np.load(PUBCHEM_DIR / "pc_off.npy", mmap_mode="r")
    pc_smiles = np.load(PUBCHEM_DIR / "pc_smiles.npy", mmap_mode="r")

    summary["external_datasets"] = {
        "coco_rows": coco_df.height,
        "coco_unique_ik14": len(coco_iks),
        "coco_mass_shape": list(coco_mass.shape),
        "coco_fp_shape": list(coco_fp.shape),
        "np_rows": np_df.height,
        "np_columns": list(np_df.columns),
        "np_ik_col": np_ik_col,
        "np_unique_ik14": len(np_iks),
        "pc_mass_shape": list(pc_mass.shape),
        "pc_off_shape": list(pc_off.shape),
        "pc_smiles_shape": list(pc_smiles.shape),
        "train_in_coco_count": len(tr_iks & coco_iks),
        "train_in_coco_pct": round(100.0 * len(tr_iks & coco_iks) / max(1, len(tr_iks)), 2),
        "train_in_np_count": len(tr_iks & np_iks),
        "train_in_np_pct": round(100.0 * len(tr_iks & np_iks) / max(1, len(tr_iks)), 2),
    }

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(safe_json(summary), f, indent=2)
    print(f"EDA completed in {summary['elapsed_sec']}s -> {OUT_JSON}")
    print(json.dumps(safe_json({k: v for k, v in summary.items() if k not in ("train_schema", "test_schema", "coco_schema")}), indent=2))


if __name__ == "__main__":
    main()
