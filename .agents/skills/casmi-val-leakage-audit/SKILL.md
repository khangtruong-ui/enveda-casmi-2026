---
name: casmi-val-leakage-audit
description: >-
  Audits a CASMI 2026 local validation panel for inference-time spectral-library
  leakage, distribution shift vs the hidden timsTOF test, and concordance with the
  Public LB. Use before trusting any local MRR@25 gain, when local and LB disagree,
  when adding a new reference library or panel, or before building a new benchmark.
---

# CASMI Validation Leakage & LB-Concordance Audit

Background: the 2026-12 audit (`results/VAL_AUDIT.md`) found the `ext_unseen_300` panel used in
PR #3–#5 shows no evidence of tracking the Public LB (post-ExtLib Spearman −0.67, p ≈ 0.10, n = 7). The causes:
- 33% of the panel has an identical spectrum (cos ≥ 0.99) in the unfiltered GNPS ExtLib;
- 0% of the panel is timsTOF;
- there was heavy multiple-comparison selection on about 146 movable molecules.

## Run
```bash
# assets (≈4 GB, CPU only, ~90 s): competition, extlib_gnps, extlib_massbank, fraghub_novel,
# np_knowledge, v2pool/train_structs.parquet under --data
python .agents/skills/casmi-val-leakage-audit/scripts/audit_val_benchmark.py \
    --data /workspace/audit_data --out results/val_audit.json
```
Outputs `results/val_audit.json` and `results/val_clean_subset_ids.json` (the molecules whose truth is absent from every
local library). It also writes a rebuilt GT parquet into `--data`.

## Checklist for ANY validation panel
1. **Library overlap:** check truth ik14 (raw and canonical) against **every** library searched at inference: GNPS ExtLib Source A, MassBank, ExtLib2, VT parent IDs, and pool metadata. Scrubbing only one library is not enough, because GNPS re-hosts MassBank and FragHub aggregates GNPS.
2. **Duplicate spectra (the key statistic):** report the fraction of panel molecules with a correct library hit at cosine ≥ 0.99. New measurements give about 0%; both timsTOF proxies give 0%. Scrub those library spectra (realistic scrub) rather than whole ik14s, because 0.80–0.99 cross-instrument hits are legitimate.
3. **Proxy comparison:** use `enveda-np-examples` (legitimate 0.80–0.99 MassBank hits, 55.6%) to judge ExtLib's real value. The `enveda-180` 0% is close to circular, because the GNPS ExtLib is about 97% train-disjoint by construction.
4. **Distribution:** compare instrument (test is 100% timsTOF), CE availability, peaks per spectrum, and spectra per molecule.
5. **LB concordance:** a panel must rank known public-LB pipelines in LB order before you trust it. Remember that n is small and the points are non-independent, so report p-values and don't overclaim. Update `LB_POINTS` in the script whenever a new LB score arrives.
6. **Selection:** report how many variants were tried and how many molecules changed. Treat changes under about ±0.01 on panels of a few hundred molecules as noise unless they replicate on an independent panel.
