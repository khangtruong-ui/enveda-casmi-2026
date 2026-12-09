# CASMI 2026 Public Notebook Lineage & Known Pitfalls

## Common Failure Modes to Check During Audit

1. **Silent Missing-Checkpoint Fallback (`0.502` repo pitfall)**
   - Calling `_discover_vnext_bundles('/kaggle/input')` for checkpoints that were never uploaded as a Kaggle dataset silently falls back to `v1 + v80`.
   - Always cross-check `datasetDataSources` in kernel metadata against every checkpoint lookup in the code.

2. **Public `test.parquet` Validation Trap**
   - Public `test.parquet` (`400` molecules) is 100% present in `train.parquet` (`enveda-180`), and 12 molecules appear in commit smoke runs (`TEST_SIGNATURE == '654e030e4173780e945252b4a5adf70b'`).
   - Scoring reruns set `IS_RERUN = True` and swap in hidden biological extracts. Never judge a change by commit-mode outputs alone.

3. **Unkeyed Global SMILES Sets Across Molecules (`banany338` V18 bug)**
   - Storing candidate SMILES in a flat `set()` (`_AN2_SET`) instead of `dict[molecule_id, set[str]]` causes cross-molecule collisions when a SMILES promoted in molecule A also naturally appears in molecule B.

4. **Redundant Double-Locking (`ICEGL_KEEP1=True` + `STRAT_ON=True`)**
   - `STRAT` already reverts the `weak` (`restpos`) stratum to `submission_pre_overlay.csv`. Adding `ICEGL_KEEP1=True` blocks valid Rank-1 isomer fixes on the remaining `nonweak` (`notrestpos`) molecules.

5. **Fork-After-CUDA Deadlock in `vt_runner.py`**
   - Calling `torch.cuda` in the parent process before `multiprocessing.get_context('fork').Pool(...)` deadlocks worker processes. Run pre-fork GPU scoring in an isolated subprocess and initialize CUDA in the parent only after the pool exits.

6. **Public LB lineage after 0.524 (verified 2026-12-08)**
   - `0.524` STRAT → `0.526` jnliang e160 (six-model KEEP1 isomer fusion) → `0.527` analog `TOP_NEIGHBOURS` 12 → `0.531` sanpier neural rank-1 swap on ICE-blind lists (`C2_ARM='a'`, `C2_CAP=15`).
   - `alexchilton/casmi26-0-527-what-moved-the-board-79-arms` keeps a 231-submission LB ledger and is the best public evidence on which kinds of change move the board.
   - Titles are not scores: e.g. `swx7ppj/...-adjudication-541` has no verified 0.541.

7. **Kaggle mechanics**
   - At most **2 concurrent GPU batch sessions** per account (a third `kernels push` fails), and a code submission is rejected (HTTP 400) until the kernel version's commit run has finished.
   - Full hidden-test reruns of the 0.531 pipeline take 6.5–8.8 h.

8. **The visible test cannot validate late stages.** All 400 visible molecules are `enveda-180` train structures, which production pools exclude. Final lists therefore miss the truth by design.

9. **Missing scorer datasets degrade silently (0.531 -> 0.519, Phase 7).** The e160 fusion and the swap need jnliang V7-CrossPhys/V7-xinst/V9/V10/V11 and
   ahmedberatozer ICEBERG/GLACIER; without them the notebook still finishes. Compare `datasetDataSources` with the base's 23 datasets first.
10. **Unshipped checkpoints (0.502, Phase 4).** vNext-A/B were looked up in a dataset that was never uploaded; the code fell back to v1+v80.
