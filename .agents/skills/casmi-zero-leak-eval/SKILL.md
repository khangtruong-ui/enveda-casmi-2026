---
name: casmi-zero-leak-eval
description: >-
  Runs strict zero-overlap identity-disjoint validation and paired-bootstrap
  comparisons for CASMI 2026 submission candidates. Use when evaluating pipeline
  changes, comparing notebook variants, checking natural-product vs synthetic
  breakdowns, or guarding against MassBank/COCONUT/test.parquet leakage.
---

# CASMI Zero-Leak Evaluation

> **WARNING (2026-12-07 audit):** `ext_unseen_300` is **not** zero-leak. The GNPS ExtLib was never scrubbed, and local `val_all` anti-correlates with the Public LB. Run the `casmi-val-leakage-audit` skill first, and report the clean subset (`results/val_clean_subset_ids.json`). See `results/VAL_AUDIT.md` and traps 6–9 in `references/leakage_traps.md`.

Evaluate any CASMI 2026 pipeline output strictly on unseen molecules with canonical tautomer-free `inchikey14` deduplication and paired-bootstrap statistical testing.

## Steps

1. Build or locate the zero-overlap benchmark (`ext_unseen_300` + `smoke24` + `massbank_no_val/spectra.parquet`):
   ```bash
   python3 -m src.eval_phase5_suite --build --out-dir work/phase5_bench
   ```
2. Score a candidate submission against the baseline using 2,000-resample paired bootstrap:
   ```bash
   python3 .agents/skills/casmi-zero-leak-eval/scripts/compare_submissions_bootstrap.py \
     --cand path/to/cand_submission.csv \
     --ref path/to/ref_submission.csv \
     --gt work/phase5_bench/ext_unseen_ground_truth.parquet
   ```
3. Check **every** slice before promoting a change:
   - `val_all` (all unseen molecules)
   - `val_true_np` (`is_true_np == True` biological natural products — never optimize synthetic MassBank at the expense of natural products)
   - `val_in_pool` (`ext_c2 + ext_c3`) and `ext_c4` (out-of-pool novel compounds)
   - `by_stratum` (`weak` vs `nonweak`) when evaluating late reranking gates.
4. Review [leakage_traps.md](./references/leakage_traps.md) whenever adding external spectral libraries, candidate pools, or GBDT features.
