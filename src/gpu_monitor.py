"""GPU telemetry monitoring and summarization utilities using nvidia-smi."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class GPUMonitor:
    """Context manager to log nvidia-smi telemetry at fixed intervals."""

    def __init__(self, log_path: str | Path, interval_sec: int = 10) -> None:
        self.log_path = Path(log_path)
        self.interval_sec = interval_sec
        self.proc: Optional[subprocess.Popen] = None
        self._fp = None

    def __enter__(self) -> "GPUMonitor":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.log_path, "w", buffering=1)
        cmd = [
            "nvidia-smi",
            "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw",
            "--format=csv,noheader,nounits",
            "-l",
            str(self.interval_sec),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._fp,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.proc is not None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        if self._fp is not None:
            self._fp.close()


def summarize_gpu_log(log_path: str | Path) -> Dict[str, dict]:
    """Parse a logged nvidia-smi CSV into per-GPU statistics."""
    rows_by_gpu: Dict[str, List[Tuple[float, float, float, float]]] = {}
    with open(log_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            gpu_idx = row[1].strip()
            try:
                util_gpu = float(row[2].strip())
                util_mem = float(row[3].strip())
                mem_used = float(row[4].strip())
                power = float(row[5].strip())
            except ValueError:
                continue
            rows_by_gpu.setdefault(gpu_idx, []).append((util_gpu, util_mem, mem_used, power))

    summary: Dict[str, dict] = {}
    for gpu_idx, vals in sorted(rows_by_gpu.items()):
        arr = np.asarray(vals, dtype=np.float64)
        u = arr[:, 0]
        m_used = arr[:, 2]
        pwr = arr[:, 3]
        # Detect severe 0% <-> 100% erratic stalls: fraction of samples <= 5% when max >= 80%
        zero_frac = float(np.mean(u <= 5.0))
        summary[f"gpu_{gpu_idx}"] = {
            "n_samples": int(len(u)),
            "gpu_util_mean": round(float(np.mean(u)), 2),
            "gpu_util_std": round(float(np.std(u)), 2),
            "gpu_util_p10": round(float(np.percentile(u, 10)), 2),
            "gpu_util_p50": round(float(np.percentile(u, 50)), 2),
            "gpu_util_p90": round(float(np.percentile(u, 90)), 2),
            "gpu_util_le_5pct_frac": round(zero_frac, 4),
            "vram_used_mb_peak": round(float(np.max(m_used)), 1),
            "vram_used_mb_mean": round(float(np.mean(m_used)), 1),
            "power_draw_w_mean": round(float(np.mean(pwr)), 2),
        }
    return summary


def summarize_all_logs(log_dir: str | Path, out_json: str | Path) -> Dict[str, dict]:
    """Summarize all gpu_*.csv files in log_dir into a single JSON file."""
    log_dir = Path(log_dir)
    out: Dict[str, dict] = {}
    for p in sorted(log_dir.glob("gpu_*.csv")):
        out[p.stem] = summarize_gpu_log(p)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--summarize":
        log_dir = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working/casmi26_work/logs"
        out_path = sys.argv[3] if len(sys.argv) > 3 else "/root/enveda-casmi-2026/results/gpu_telemetry_summary.json"
        res = summarize_all_logs(log_dir, out_path)
        print(json.dumps(res, indent=2))
    else:
        print("Usage: python -m src.gpu_monitor --summarize [log_dir] [out_json]")
