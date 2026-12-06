# CASMI 2026 Leakage Traps & Validation Hygiene

1. **Public `test.parquet` Overlap:** All 400 molecules in public `test.parquet` are present in `train.parquet` (`enveda-180`). Never tune hyperparameters or gates on public `test.parquet`.
2. **MassBank Self-Match:** When evaluating on `massbank_unseen` molecules, always override MassBank ExtLib with `massbank_no_val/spectra.parquet` (which strips all validation `inchikey14`s).
3. **`coco_candidates.parquet` & `in_train_ref`:** `coco_candidates.parquet` has 0.00% overlap with `train.parquet`, and `in_train_ref` is always 0 for unseen validation folds. Never use `in_coconut` or `in_train_ref` as supervised features on Fold 0.
4. **Synthetic MassBank Distribution Skew:** Unweighted external benchmarks can include non-NP drugs/synthetics where `NPX` or `VT0` looks neutral or slightly negative, whereas Kaggle's hidden test consists of biological extracts. Always gate on **both** `val_all` and `val_true_np`.
5. **Tautomer-Canonical InChIKey-14 Deduplication:** The official metric deduplicates candidate lists by tautomer-canonicalized stereo-free `inchikey14`. Always use `canonical_ik14` when scoring and verify uniqueness with `src/verify_submission.py`.
