---
name: kaggle-notebook-audit
description: >-
  Performs forensic verification of public or internal Kaggle notebooks for the
  CASMI 2026 competition. Use when asked to verify whether a reference Kaggle
  notebook is reliable, check for data leakage, decompress obfuscated lzma/base85
  cells, inspect live Kaggle execution logs, or compare two notebook variants.
---

# Kaggle Notebook Forensic Audit

Verify whether a Kaggle notebook is reproducible, leak-free, and free of silent fallbacks or structural bugs before adopting it as a baseline.

## Workflow

1. Run the automated auditor to pull notebook source, metadata, and execution logs, decompress any `lzma`/`base85` cells, and check static invariants:
   ```bash
   python3 .agents/skills/kaggle-notebook-audit/scripts/audit_kaggle_notebook.py \
     --slug owner/kernel-slug \
     --compare-slug owner2/kernel-slug2 \
     --out results/audit_slug.json
   ```
2. Review the emitted JSON report for:
   - **Data sources (`datasetDataSources`, `kernelDataSources`)**: confirm zero private-only inputs if public reproducibility is required.
   - **Decompressed payloads**: inspect all `_v66ag_body` or `exec(compile(...))` cells and verify SHA-256 hashes.
   - **Execution log health**: confirm no silent fallback messages (`falling back`, `skipped`, `inf`, `unavailable`, `not attached`).
   - **Known CASMI26 pitfalls**: consult [casmi26_lineage_and_pitfalls.md](./references/casmi26_lineage_and_pitfalls.md).
3. Validate empirical performance on an identity-disjoint, zero-overlap benchmark using the `casmi-zero-leak-eval` skill rather than trusting public LB deltas alone.
