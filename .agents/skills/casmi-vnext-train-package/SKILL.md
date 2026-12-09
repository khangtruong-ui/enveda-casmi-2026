---
name: casmi-vnext-train-package
description: >-
  Retrain the from-scratch vNext-A/B CASMI26 spectrum scorers on a rented GPU, package them as a Kaggle dataset bundle, and
  smoke-test the scoring stage on a local pipeline state. Use only when a Kaggle dataset input is allowed (the Phase 7 user could only
  submit notebooks, so this path did NOT ship).
---

# vNext-A/B: train, package, test

Measured on an RTX 3060 12 GB, 7.7-core cgroup CPU quota (Phase 7): total ~3.7 h.

1. **Cache** (30 min, CPU-bound RDKit tautomer canonicalisation; needs `pip install pyarrow`):
   `python -m src.prepare_vnext_cache --train-path /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet --out-dir /workspace/casmi_assets/vnext_cache --workers 40`
   Expect 2,430,332 spectra / 273,833 molecules. Link `/workspace/casmi_assets/casmi-spectrum-model-v1` -> the mirrored `casmi-spectrum-model-v1` dataset (the trainer copies its `features.py`).
2. **Train** (holdout, no refit; the pairwise-attention model uses ~7-12 GB VRAM, so do not share the GPU with the pipeline):
   - A: `--arch vnext --width 384 --layers 6 --embedding 384 --np-sample-weight 2.0 --epochs 40 --patience 40` (79 min, diag 0.737)
   - B: `--layers 8 --embedding 512 --mol-hidden 1536 --n-views 2 --temperature 0.07 --soft-tani-weight 0.5 --epochs 30` (120 min, diag 0.775)
3. **Package**: `python phase7/scripts/package_vnext_dataset.py --a <A> --b <B> --out <dir> --id <owner>/<slug>` then `kaggle datasets create -p <dir> --dir-mode zip`
   (private; subfolders are kept). The checkpoint is named `vnext_model.pt` and `config_used.json` is not shipped so no `final_model.pt` glob in the 0.531 pipeline picks it up.
4. **Smoke test**: `python /workspace/mods/neural_scores.py <bundle> vnext_model.pt /kaggle/working/frozen_candidate_evidence.parquet /kaggle/working/effective_query_spectra.parquet out.parquet cuda`
   (`/workspace/mods` = `python phase7/scripts/extract_modules.py /tmp/dec/cell05.py /workspace/mods`). 80 molecules in 28 s.
5. **Blend**: `src/build_phase7_notebooks.py` (`vnext_w`, `VNEXT_BLOCK`), unit test `python -m src.test_phase7_vnext_blend`.

Caveats: the dataset *version id* is not available from the API, so it cannot be pinned in an ipynb; the user must attach it by hand.
Local panels do not track the LB (results/VAL_AUDIT.md), so the diag MRR above proves training, not LB gain.
