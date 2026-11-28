"""Generate final submission.csv from reranked test predictions."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.chemistry import canonicalize_smiles
from src.metrics import deduplicate_by_ik14

COMP_DIR = Path("/kaggle/working/casmi26_data/competition")
CACHE_DIR = Path("/kaggle/working/casmi26_work/cache")
OOF_DIR = Path("/kaggle/working/casmi26_work/oof")
OUT_SUB = Path("/kaggle/working/casmi26_work/submission.csv")
RESULTS_DIR = Path("/root/enveda-casmi-2026/results")


def main() -> None:
    t0 = time.time()
    sample_sub = pd.read_csv(COMP_DIR / "sample_submission.csv")
    test_queries = pd.read_parquet(CACHE_DIR / "cand_test_queries.parquet")
    test_reranked = pd.read_parquet(OOF_DIR / "test_reranked.parquet")

    mol_ids = test_queries["molecule_id"].tolist()
    sorted_df = test_reranked.sort_values(["q_idx", "final_score"], ascending=[True, False])

    pred_by_mol: Dict[str, str] = {}
    cand_counts: List[int] = []
    top1_tiers = {"train_ref": 0, "coconut": 0, "np_table": 0, "pubchem_only": 0}
    top1_scores: List[float] = []

    for qi, grp in sorted_df.groupby("q_idx", sort=False):
        mid = mol_ids[int(qi)]
        smis = grp["cand_smiles"].tolist()
        iks = grp["cand_ik14"].tolist()
        dedup_smis, _ = deduplicate_by_ik14(smis, iks, max_k=25)
        # Canonicalize cleanly
        clean_smis = []
        for s in dedup_smis:
            cs = canonicalize_smiles(s)
            clean_smis.append(cs if cs else s)
        pred_by_mol[mid] = ";".join(clean_smis) if clean_smis else "CCO"
        cand_counts.append(len(clean_smis))

        r0 = grp.iloc[0]
        top1_scores.append(float(r0["final_score"]))
        if r0["in_train_ref"]:
            top1_tiers["train_ref"] += 1
        elif r0["in_coconut"]:
            top1_tiers["coconut"] += 1
        elif r0["in_np_table"]:
            top1_tiers["np_table"] += 1
        else:
            top1_tiers["pubchem_only"] += 1

    # Align strictly to sample_submission molecule_id order
    out_df = pd.DataFrame(
        {
            "molecule_id": sample_sub["molecule_id"],
            "smiles": [pred_by_mol.get(mid, "CCO") for mid in sample_sub["molecule_id"]],
        }
    )
    OUT_SUB.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUB, index=False)

    stats = {
        "n_rows": len(out_df),
        "avg_candidates_per_mol": round(float(np.mean(cand_counts)), 2),
        "min_candidates": int(np.min(cand_counts)) if cand_counts else 0,
        "pct_full_25": round(100.0 * float(np.mean(np.array(cand_counts) == 25)), 2),
        "top1_tier_breakdown": top1_tiers,
        "top1_final_score_stats": {
            "min": round(float(np.min(top1_scores)), 4),
            "median": round(float(np.median(top1_scores)), 4),
            "mean": round(float(np.mean(top1_scores)), 4),
            "max": round(float(np.max(top1_scores)), 4),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "test_submission_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote submission to {OUT_SUB} -> stats:", json.dumps(stats))


if __name__ == "__main__":
    main()
