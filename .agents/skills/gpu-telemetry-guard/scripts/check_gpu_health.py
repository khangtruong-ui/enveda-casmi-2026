"""Summarize and health-check an nvidia-smi telemetry CSV log."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from src.gpu_monitor import summarize_gpu_log


def active_stats(log_path: Path) -> Dict[str, dict]:
    rows_by_gpu: Dict[str, List[Tuple[float, float, float, float]]] = {}
    with open(log_path, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 6:
                continue
            try:
                g = row[1].strip()
                vals = (float(row[2]), float(row[3]), float(row[4]), float(row[5]))
            except ValueError:
                continue
            rows_by_gpu.setdefault(g, []).append(vals)

    out: Dict[str, dict] = {}
    for g, vals in sorted(rows_by_gpu.items()):
        arr = np.asarray(vals, dtype=np.float64)
        u = arr[:, 0]
        nz = u[u > 0.0]
        if len(nz) == 0:
            out[f"gpu_{g}"] = {"active_samples": 0, "active_mean": 0.0, "active_p50": 0.0}
        else:
            out[f"gpu_{g}"] = {
                "active_samples": int(len(nz)),
                "active_mean": round(float(nz.mean()), 2),
                "active_std": round(float(nz.std()), 2),
                "active_p10": round(float(np.percentile(nz, 10)), 2),
                "active_p50": round(float(np.percentile(nz, 50)), 2),
                "active_p90": round(float(np.percentile(nz, 90)), 2),
                "active_le_5pct_frac": round(float(np.mean(nz <= 5.0)), 4),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate GPU telemetry log health.")
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--update-summary", type=Path, default=None)
    args = ap.parse_args()

    full = summarize_gpu_log(args.log)
    act = active_stats(args.log)
    report = {"log": str(args.log), "full_window": full, "active_window": act}

    if args.update_summary is not None:
        name = args.run_name or args.log.stem
        existing = json.loads(args.update_summary.read_text()) if args.update_summary.is_file() else {}
        existing[name] = {**full, "active_window": act}
        args.update_summary.parent.mkdir(parents=True, exist_ok=True)
        args.update_summary.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
