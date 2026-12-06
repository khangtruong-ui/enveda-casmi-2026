---
name: gpu-telemetry-guard
description: >-
  Monitors GPU utilization and VRAM via nvidia-smi during CASMI 2026 pilots,
  training, and inference runs to prevent erratic 0%/100% starvation or
  fork-after-CUDA deadlocks. Use whenever launching GPU workloads or auditing
  GPU telemetry logs.
---

# GPU Telemetry Guard

Ensure smooth GPU saturation across neural scoring, virtual-tier reranking, and forward fragmentation simulators (`ICEBERG` / `GLACIER`).

## Steps

1. Wrap GPU-bound Python workloads with `GPUMonitor` from `src/gpu_monitor.py`:
   ```python
   from src.gpu_monitor import GPUMonitor
   with GPUMonitor("work/logs/gpu_my_run.csv", interval_sec=5):
       ...
   ```
2. Immediately after a pilot or full run, summarize and validate GPU health:
   ```bash
   python3 .agents/skills/gpu-telemetry-guard/scripts/check_gpu_health.py \
     --log work/logs/gpu_my_run.csv \
     --run-name my_run \
     --update-summary results/gpu_telemetry_summary.json
   ```
3. Inspect both full-run and active-phase (`util > 0%`) statistics (`gpu_util_mean`, `gpu_util_std`, `gpu_util_p10/p50/p90`, `gpu_util_le_5pct_frac`, `vram_used_mb_peak`).
4. If active-phase `<= 5%` idle fraction exceeds `0.35` or `0% <-> 100%` oscillation occurs:
   - Check for CPU `np.unpackbits` / RDKit inside the GPU batch loop (move unpacking onto GPU via `bits_lut`).
   - Check whether `vt_runner.py` is running FPNet/transformers on `cpu` instead of a pre-fork `cuda` subprocess.
   - Ensure multi-GPU Kaggle environments shard `ICEBERG` (`cuda:0`) and `GLACIER` (`cuda:1`) concurrently instead of leaving `cuda:1` idle.
