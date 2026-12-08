# Phase 6 artifacts

Everything from the Phase 6 instance (2026-12-08) that is needed to rebuild, rerun or audit the work. See
[METHODOLOGY §13](../METHODOLOGY.md) and [`results/phase6_trials.json`](../results/phase6_trials.json) for the reasoning.

| Path | What |
|---|---|
| `base_0531/` | `sanpier/casmi26-lb-0-531-neural-rank-1-swap` V1 as scored (0.531 public LB) + its `kernel-metadata.json` (input list). Base for `src/build_phase6_variants.py`. |
| `variants/S1_a30, S2_a15b15, S3_a30b15/` | The exact notebooks + metadata pushed as private kernels `khangtruong1108/casmi26-p6-*`. S1 was deleted on Kaggle (slot freed); S2 = v3, S3 = v1. |
| `reference_notebooks/` | Public notebooks reviewed in Phase 6 (`owner_slug/`), unmodified, with their Kaggle metadata. Credit goes to their authors on Kaggle. |
| `commit_run_audits/` | Stage audit JSONs from the public 0.531 commit run (12 visible molecules), e.g. `c2a_real_audit.json` (swap arm stats), `e160_..._audit.json`. Per-molecule outputs are intentionally not included. |
| `scripts/fetch_kaggle_inputs.sh` | Mirror all notebook inputs into `/kaggle/input`. Datasets > 2 GB are fetched file by file, and a failed whole-dataset zip falls back to per file. Runs `fix_input_layout.py` after each per-file dataset. |
| `scripts/fix_input_layout.py` | Repairs per-file downloads that Kaggle CLI 2.x nests one directory too deep. Without it the v4g stage fails "dataset files differ from MANIFEST.json". |
| `scripts/run_local.py` | Local scoring-rerun harness: runs the notebook on a visible-test subset (`IS_RERUN` path), then replays the swap cell per arm (`C2_ARMS`, optional diagnostic overrides). |
| `scripts/visible_swap_precision.py` | Per-swap win/loss against the visible truth. Diagnostic only, see the caveats in the docstring. |
| `local_runs/` | Run logs, swap audits (per-molecule SMILES stripped), visible win/loss aggregates and GPU telemetry from the 2026-12-08 local runs (METHODOLOGY §13.6). |
| `scripts/watch_kernels.sh` | Print Kaggle kernel status changes (queue watching). |
| `scripts/recover_visible_truth.py`, `scripts/score_visible.py` | Visible-test truth via spectral match to `enveda-180` train, and an MRR@25 scorer. The truth file is competition-derived: keep it local. |

Rebuild the variants and `submission.ipynb`:
```bash
python -m src.build_phase6_variants --base phase6/base_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb \
  --meta phase6/base_0531/kernel-metadata.json --out-dir /tmp/variants --owner <kaggle user> \
  --submission-out submission.ipynb --submission-arms "{'a': 15}"
python -m src.decode_notebook_cells phase6/base_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb /tmp/dec   # cell38.py = scored swap cell
N_MOL=400 python -m src.test_phase6_swap /tmp/dec/cell38.py
```

## Local run (verified 2026-12-08 on a 200 GB / RTX 3060 12 GB / 24 vCPU / 22.6 GB-RAM-cap instance)
```bash
pip install kaggle six lightgbm scikit-learn scipy numba matplotlib rdkit seaborn nbclient ipykernel "pandas<3"
bash phase6/scripts/fetch_kaggle_inputs.sh phase6/base_0531/kernel-metadata.json      # ~25 min at ~100 MB/s, 104 GB
python phase6/scripts/run_local.py --nb submission.ipynb --n-mol 80 --seed 0 --out /workspace/p6run \
  --arms "a15={'a': 15}" "a15b15={'a': 15, 'b': 15}" "a15b15_open={'a': 15, 'b': 15}|C2_LIB_GUARD=None"
```
- Use `--n-mol` ≥ 1 so the subset's signature differs from the visible test. The notebook then takes the scoring-rerun path, not the 12-molecule commit smoke.
- Visible molecules are all library-matched, so guarded arms never fire. Open the guard (`|C2_LIB_GUARD=None`) to exercise the write path.
- Pitfalls: `fetch_kaggle_inputs.sh` must run from the repo root (fixed: it now resolves META before `cd`). Never point `run_local.py` at a scratch notebook while you still need `/kaggle/working`, because it wipes that directory.
- Measured: 54 min for 80 molecules, 65 min for 120. GPU mostly idle (CPU-bound pipeline). Peak VRAM 11.8 GB, peak anonymous RAM about 16 GB.

## Machine needed for a local end-to-end run

The Phase 6 instance (32 GB disk, 8 GB RTX 3060 Ti) was too small. Measured input sizes, uncompressed, from paginated file listings. A single-page listing under-reports large datasets, e.g. it showed about 0 GB for the PubChem prior:

| Item | Size |
|---|---:|
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` (129 files, largest 6.0 GB) | 80.4 GB |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` (237 files, largest 5.5 GB) | 20.1 GB |
| `ishankarnick/casmi26-vt0` | 4.5 GB |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | 1.1 GB |
| 19 other datasets | ~1.7 GB |
| **All 23 datasets** | **107.8 GB** |
| Competition data (`train.parquet` 3.0 GB + test + sample) | 3.1 GB |
| `popwenman/casmi26-scorer-train-v80` output | < 1 GB (not measured) |

Disk budget:

| | GB |
|---|---:|
| Inputs | ~112 |
| Download headroom with per-file fetch (largest file zipped + unzipped) | ~12 |
| `/kaggle/working` stage outputs (Kaggle caps it at 20 GB) | ~20 |
| OS + Python env + torch/CUDA wheels + caches | ~20 |
| **Minimum** | **~165** |

**Recommendation: ≥ 200 GB disk.** If you download whole-dataset zips instead of using `fetch_kaggle_inputs.sh`, add the size of the PubChem-prior zip on top (it was still growing past 20 GB when it was stopped), which means about 250 GB.

Other resources: a **≥ 16 GB VRAM GPU** (the pipeline is built for a Kaggle T4 16 GB; ICE/GL alone peaked at 3.8 GB in a 12-molecule run, while earlier full runs peaked at 7.4–15 GB) and **≥ 32 GB RAM**, matching the Kaggle T4 box (about 29 GB). Expect about 1 h for the 12-molecule commit smoke run on a T4, and 6.5–8.8 h for a full 400-molecule run.

Python packages beyond the PyTorch image: `lightgbm`, `scikit-learn`, `scipy`, `numba`, `matplotlib`, `rdkit`, and `kaggle` (+ `six`). ICEBERG/GLACIER ship their own wheels inside their datasets.
