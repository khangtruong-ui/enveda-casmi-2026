"""Strict verification of submission.csv format, RDKit validity, and IK14 uniqueness."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SAMPLE_SUB = Path("/kaggle/working/casmi26_data/competition/sample_submission.csv")
SUB_PATH = Path("/kaggle/working/casmi26_work/submission.csv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", type=Path, default=SUB_PATH)
    ap.add_argument("--sample", type=Path, default=SAMPLE_SUB)
    args = ap.parse_args()

    sample = pd.read_csv(args.sample)
    sub = pd.read_csv(args.submission)

    assert list(sub.columns) == list(sample.columns), f"Columns mismatch: {sub.columns} vs {sample.columns}"
    assert len(sub) == len(sample), f"Row count mismatch: {len(sub)} vs {len(sample)}"
    assert (sub["molecule_id"].to_numpy() == sample["molecule_id"].to_numpy()).all(), "molecule_id order mismatch!"
    assert sub["smiles"].isnull().sum() == 0, "Null smiles found!"

    total_smis = 0
    for row_idx, smi_str in enumerate(sub["smiles"]):
        parts = [p for p in str(smi_str).split(";") if p]
        assert 1 <= len(parts) <= 25, f"Row {row_idx} has {len(parts)} candidates"
        seen_ik = set()
        for p in parts:
            mol = Chem.MolFromSmiles(p)
            assert mol is not None, f"Row {row_idx} invalid SMILES: {p}"
            ik14 = Chem.MolToInchiKey(mol)[:14]
            assert ik14 not in seen_ik, f"Row {row_idx} duplicate IK14 {ik14}"
            seen_ik.add(ik14)
            total_smis += 1

    print(f"verify_submission PASSED: {len(sub)} molecules, {total_smis} valid unique SMILES (avg {total_smis/len(sub):.2f}/mol).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
