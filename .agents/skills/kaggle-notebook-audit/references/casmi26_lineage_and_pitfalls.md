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
