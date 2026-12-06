"""Compare two CASMI 2026 submissions with exact canonical IK14 MRR@25 and paired bootstrap."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase5_suite import evaluate_phase5, paired_compare


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-leak paired bootstrap comparison for CASMI26 submissions.")
    ap.add_argument("--cand", type=Path, required=True, help="Candidate submission CSV.")
    ap.add_argument("--ref", type=Path, required=True, help="Reference baseline submission CSV.")
    ap.add_argument("--gt", type=Path, default=REPO_ROOT / "work" / "phase5_bench" / "ext_unseen_ground_truth.parquet")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = {
        "candidate": evaluate_phase5(args.cand, args.gt),
        "reference": evaluate_phase5(args.ref, args.gt),
        "paired_bootstrap": paired_compare(args.cand, args.ref, args.gt, n_boot=args.n_boot),
    }
    txt = json.dumps(res, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
        print(f"Wrote comparison to {args.out}")
    else:
        print(txt)


if __name__ == "__main__":
    main()
