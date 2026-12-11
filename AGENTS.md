# AGENTS.md — Enveda CASMI 2026 Agent Guidelines

## 1. Mission & Problem Overview

### Competition Problem
This repository targets Kaggle's **[Enveda CASMI 2026 — Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)** competition:
- **Task:** Given one or more tandem mass spectra (MS/MS peak lists of `m/z` and intensity, precursor `m/z`, adduct, polarity, and collision energy) measured for an unknown compound (`molecule_id`), predict an ordered list of up to **25 candidate SMILES** representing the molecule's 2D chemical structure.
- **Evaluation Metric:** **Mean Reciprocal Rank @ 25 (`MRR@25`)**, matching predicted structures to ground truth by **2D structural identity (14-character InChIKey / `inchikey14`)**. Predictions must be semicolon-separated valid SMILES, deduplicated by `inchikey14`.
- **Dataset & External Candidate Pools:**
  - `train.parquet`: `2,539,608` MS/MS spectra across `275,810` unique `inchikey14` compounds from 11 spectral libraries (`93.8%` of molecules have multiple spectra across collision energies/adducts).
  - External chemical structure pools (used **strictly as candidate pools and literature/NP priors** — never pretrained weights): COCONUT 2.0 (`436,389`), Natural Products Knowledge Table (`153,964`), and PubChem 106M (`105,875,489`).
  - `test.parquet` (public): `400` molecules (`1,213` spectra) that overlap `enveda-180` in `train.parquet` and serve strictly as an inference smoke test; Kaggle swaps in hidden biological-extract spectra at evaluation rerun time.
- **Submission Constraint:** This is an **offline Kaggle Code Competition** — submissions must run inside a Kaggle Notebook with internet disabled and output `/kaggle/working/submission.csv`.

### Primary Objective: Pursue a Better Score
Your overarching goal is to **systematically improve `MRR@25`** over the current Prototype v1 baseline while preserving strict scientific rigor, zero data leakage, and from-scratch training integrity (all neural models and rankers trained strictly from scratch on `train.parquet`; no external pretrained model weights).

#### Current Baseline (Prototype v1 — Fold 0 Identity-Disjoint Panel, `N = 5,000`)
| Metric | Prototype v1 Final Ensemble | Pool Recall Ceiling |
| :--- | :---: | :---: |
| `val_all` MRR@25 | **0.0849** | `0.1816` |
| `val_np_lib` MRR@25 | **0.1373** | `0.2997` |
| `val_in_pool` MRR@25 (`N = 908`) | **0.4676** | `1.0000` |
| `val_in_pool` R@1 / R@5 / R@25 | **33.9% / 62.6% / 86.6%** | `100%` |

See `METHODOLOGY.md` (especially Section 8) for the detailed error analysis and highest-leverage improvement opportunities:
1. **Stage-0 Candidate Pool Recall** (eliminating the `max_pc_val=300` arbitrary isomer subsampling bottleneck via PubChem popularity priors, molecular formula/element prediction, and/or full-bucket fast GPU/packed-bit scoring).
2. **Stronger & Multi-Fold Neural Models** (scaling `PeakSetTransformer`, pair-wise `m/z` difference attention, longer training, 5-fold ensembles).
3. **End-to-End Multi-Spectrum Fusion** (jointly fine-tuning `MultiSpecSetNet` with unfrozen top backbone blocks across complementary adducts/polarities/CEs).
4. **Isomer Disambiguation & Richer Stage-2 Features** (in-silico fragmentation/subformula matching, calibrated scoring heads, refined GBDT/neural reranking).

---

## 2. Validation Integrity & Non-Negotiable Rules

1. **Strict Identity-Disjoint Splits:** Always split by `inchikey14` (never by spectrum). Keep all preprocessing/normalization statistics (`desc_stats.npz`), OOF Bayesian LLR reliability weights, and Stage-2 GBDT `GroupKFold(inchikey14)` strictly leakage-free.
2. **Never Tune on `test.parquet`:** Public `test.parquet` is a placeholder overlapping `train.parquet`. All modeling, retrieval, and ensembling decisions must be driven by identity-disjoint validation.
3. **Avoid Known Database Leakage Traps:** `coco_candidates.parquet` has `0.00%` overlap with `train.parquet`, and `in_train_ref` is always `0` for unseen validation folds. Never include `in_coconut`, `in_train_ref`, or `in_pubchem` as Stage-2 GBDT features unless explicitly validated against leakage.
4. **Always Report Unconditional & Conditional Metrics:** Report `val_all` MRR@25, `val_np_lib` MRR@25, `val_in_pool` MRR@25 (plus R@1, R@5, R@25), and the **Stage-0 pool recall ceiling** so candidate retrieval gains and reranking gains are never conflated.
5. **Study More:** It is possible to look at shared notebooks.
6. **Validate the validator (2026-12-07 audit, `results/VAL_AUDIT.md`):** the `ext_unseen_300` panel (N=271) used in PR #3–#5 is **not** leak-free. 33% of its molecules have an identical spectrum in the unfiltered GNPS ExtLib. It has no timsTOF spectra, and its `val_all` shows no evidence of tracking the Public LB (post-ExtLib Spearman −0.67, p ≈ 0.10, n = 7). Before trusting a local gain, run `.agents/skills/casmi-val-leakage-audit`. Report the clean subset (`results/val_clean_subset_ids.json`), and check that the panel ranks known LB pipelines in LB order.

7. **Kaggle indefinite-queue outage (Dec 2026, assume it is still active):** Kaggle kernel commits can sit in `QUEUED` for up to ~12 h. **Do not push Kaggle kernels or submit**, and do not wait on Kaggle while the GPU idles. Ship ready-to-push notebooks and commands in the PR, and the user runs them from the pushed commits. Verify locally (`phase6/scripts/fetch_kaggle_inputs.sh` + a local `/kaggle` mirror). See `.agents/skills/kaggle-queue-outage`.

8. **Notebook-only hand-off (Phase 7, 2026-12-09):** the user can only *submit notebooks* and read their public score. They cannot attach extra datasets, read notebook outputs or run anything else. So (a) a shipped notebook may use **only inputs that are pinned inside the `.ipynb`** (`metadata.kaggle.dataSources`, see `phase7/kaggle_notebook_metadata_0531.json`); trained weights that would need a new Kaggle dataset cannot ship, and the API does not expose dataset *version* ids, so a freshly uploaded dataset cannot be pinned; (b) every notebook starts with the **strict pre-flight cell** (`src/build_phase7_notebooks.py`), which raises when an input is missing. A missing input otherwise degrades the 0.531 pipeline silently: the repo's own copy scored **0.519 instead of 0.531** because 7 of 23 inputs were absent (`phase7/README.md`). Check a kernel's `kernel-metadata.json` `dataset_sources` against `phase6/base_0531/kernel-metadata.json` before blaming code. Put any unavoidable manual step at the top of the PR under "Manual steps".

9. **Read the LB ledger before designing variants (Phase 9, 2026-12-11):** the user submits every hand-off notebook as a new version of the kernel `khangtruong1108/submission`. Map versions to notebooks by hashing their code cells (`kaggle kernels pull khangtruong1108/submission/<version>`, read-only) and `kaggle competitions submissions` (see `phase9/README.md`). A public input that another public notebook already pins (`metadata.kaggle.dataSources` `datasetVersion` id) *can* be added: copy that id into the ipynb and the strict pre-flight.
---

## 3. Experimental Methodology: Small Experiments Before Real Training

Do **not** jump straight into multi-hour full training runs with untested ideas. Follow a disciplined **hypothesis -> small experiment -> verify -> scale** loop:

1. **Formulate Hypothesis & Reasoning First:** Before running any experiment, document *what* you are changing, *why* you expect it to improve `MRR@25` (or throughput/recall), and *what metric* defines success.
2. **Run a Fast Small-Scale Pilot / Micro-Benchmark First:**
   - Validate code correctness, data flow, VRAM footprint, GPU utilization smoothness, and directional metric gain on a fast pilot (e.g., short step budget / 1–2 epochs, Fold 0 subset, or targeted component ablation) before launching full-scale training.
   - Compare every trial apples-to-apples against the current best baseline on the same validation protocol.
3. **Gate Full Training on Evidence:**
   - Promote an idea to full-scale training **only** when the small experiment demonstrates a genuine improvement (or removes a verified bottleneck) with clean, stable GPU utilization.
   - If a small experiment regresses, stalls, or shows no meaningful lift, stop early, revert the experimental code changes, and **record the negative result and reasoning** so it is documented in the final PR.
4. **Log Every Trial:** Maintain structured records (in `results/` and your experiment notes) of every trial's ID, configuration, hypothesis/reasoning, small-pilot vs. full-run metrics, wall-clock time, GPU telemetry, and keep/discard decision.

---

## 4. GPU Utilization Monitoring (Prevent Erratic 0% / 100% Usage)

Erratic GPU utilization (oscillating randomly between `0%` and `100%`) wastes compute budget and indicates data-pipeline starvation, CPU/RDKit blocking, host-to-device synchronization stalls, or poorly sized batches/chunks.

### Mandatory Monitoring Protocol
- **Monitor Every GPU Workload:** Wrap or run all GPU-bound micro-benchmarks, training jobs, inference passes, and GPU spectral searches with continuous `nvidia-smi` telemetry via `src/gpu_monitor.py` (`GPUMonitor` context manager or background `nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv,noheader,nounits -l 5`).
- **Inspect Telemetry During & Immediately After Small Pilots:** Do not wait until a multi-hour run finishes to discover GPU stalls. Check the telemetry log right after your small pilot (and periodically during long runs) using `src/gpu_monitor.py --summarize`.
- **Target Smooth GPU Saturation (Active Phase):**
  - Check `gpu_util_mean`, `gpu_util_std`, `gpu_util_p10`, `gpu_util_p50`, `gpu_util_p90`, and `gpu_util_le_5pct_frac` (excluding natural job startup/teardown tails).
  - Healthy training should stay smoothly saturated (e.g., `p50 >= 95%`, high `p10`, low `std`, and near-zero `<= 5%` idle spikes during active epochs).
- **Mandatory Remediation When Erratic 0% <-> 100% Usage Occurs:**
  - If you observe frequent drops to `0%`–`5%` alternating with `100%` during active execution, **halt the run and fix the bottleneck before scaling up**.
  - Common fixes in this codebase:
    - Keep compact arrays in RAM and use vectorized `__getitems__` batch slicing (`src/dataset.py`) instead of per-sample Python loops.
    - Move spectral augmentations, binning/scattering, and similarity math onto GPU tensors.
    - Use `pin_memory=True`, `non_blocking=True`, and tune `DataLoader` workers/prefetching (or avoid multiprocessing pickle overhead for in-memory tensors).
    - Pre-cache RDKit fingerprints/descriptors offline rather than computing them inside training loops.
    - Use appropriately sized GPU streaming chunks (avoiding both tiny kernel-starved chunks and CUDA OOMs).
- **Persist Telemetry:** Update `results/gpu_telemetry_summary.json` with summaries for your key pilot and full training runs.

---

## 5. Producing the Kaggle Submission Notebook (`submission.ipynb`)

When your best pipeline is validated, you **must produce the submission-ready Kaggle notebook by editing the existing `submission.ipynb`** in the repository root:

1. **Edit `submission.ipynb` Directly:** Do not create a separate duplicate notebook (`submission_v2.ipynb`, etc.); update `submission.ipynb` cleanly so it reflects the final winning architecture, candidate retrieval, feature engineering, ensembling, and post-processing.
   - *Exception (Phase 7, only when the user asks for several hand-off notebooks):* `submission/submission_1.ipynb` … `submission/submission_N.ipynb`, built by a script (`src/build_phase7_notebooks.py`, Phase 8: `src/build_phase8_notebooks.py`, Phase 9: `src/build_phase9_notebooks.py` on the best-scoring `submission_6`, LB 0.535) from the verified base; `submission.ipynb` is kept equal to the best verified public score (Phase 9: `submission_6`, 0.535; before: `submission_1`).
2. **Offline Kaggle Compatibility:**
   - Ensure the notebook runs end-to-end with **internet disabled** on Kaggle GPU environments, reading strictly from read-only `/kaggle/input/...` paths and writing all artifacts and final output to `/kaggle/working/submission.csv`.
   - Keep dependency requirements explicit at the top cell (e.g., `rdkit`) and avoid hardcoded local paths (like `/root/...` or `/home/dev/...`).
   - Respect Kaggle runtime and GPU VRAM limits (include memory cleanup `gc.collect()` / `torch.cuda.empty_cache()` and chunked scoring where needed).
3. **End-to-End Verification:**
   - Before main code execution, the notebook should include verification if required data sources are included in the notebook input. Note the data sources' links if possible.
   - Verify the notebook structure is valid JSON (`.ipynb`), executes cleanly without errors, and keeps all helper/model code in sync with `src/`.
   - Confirm the produced `submission.csv` passes all `src/verify_submission.py` checks: exact `molecule_id` alignment with `sample_submission.csv`, zero empty/NaN entries, valid RDKit-canonicalized SMILES, and up to 25 strictly unique `inchikey14` structures per row.

---

## 6. Branching, Pull Request & Final Report Requirements

1. **Work on a Dedicated Branch:** Create a descriptive feature/experiment branch off `main` (e.g., `exp/phase2-recall-and-scaling`) for all development, experiments, `results/` updates, and `submission.ipynb` edits.
2. **Keep Repository Clean:** Update `src/`, `results/`, `METHODOLOGY.md` (or `README.md` if headline numbers change), and `submission.ipynb`. Do not commit large binary weights, raw datasets, or temporary cache artifacts (check `.gitignore`).
3. **Open a Pull Request When Done:** Once your final experiments, verification checks, and `submission.ipynb` edits are complete, push your branch and **open a Pull Request** into `main`.
4. **Mandatory PR Description Contents:** Your PR body **must** clearly and thoroughly document:
   - **Summary & Achievements:** Headline score progression from Prototype v1 (`0.0849` `val_all` / `0.1373` `val_np_lib` / `0.4676` `val_in_pool`) to your final result, including pool recall ceiling and R@1/R@5/R@25.
   - **Complete Trial Log (Every Trial — Kept & Discarded):** For **every** small experiment and full training run conducted, include:
     - Trial name/ID and scale (small pilot vs. full training).
     - **Reasoning / Hypothesis:** Why this trial was chosen, what bottleneck or hypothesis it tested, and how small-experiment results informed the decision to scale up, pivot, or discard.
     - **Quantitative Results:** Exact metrics (`val_all`, `val_np_lib`, `val_in_pool` MRR@25, R@1/5/25, pool recall ceiling, wall-clock duration) and delta vs. baseline.
     - **Outcome:** Promoted to final pipeline / discarded / pivoted.
   - **GPU Utilization Telemetry Summary:** Table of GPU stats (`mean`, `std`, `p10/p50/p90`, `<=5%` fraction, peak VRAM) verifying smooth, non-erratic GPU utilization across pilots and full runs, plus any bottleneck fixes made if erratic 0%/100% usage occurred.
   - **Kaggle Notebook (`submission.ipynb`) Summary & Verification:** Summary of changes made to `submission.ipynb`, runtime/VRAM expectations on Kaggle, and verification results for `submission.csv`.
5. **Destroy the running instance:**
   - **Vast.ai instances:** push your branch and open the PR first (nothing on the instance survives). Then run `bash .agents/skills/vast-instance-teardown/scripts/destroy_instance.sh 60 60 30`. It waits a 60 s grace period, issues `vastai destroy instance $CONTAINER_ID --api-key $CONTAINER_API_KEY`, then keeps a detached watchdog that re-checks the status every 60 s. If the instance is still alive, it re-issues destroy **immediately, without sleeping**. A plain `sleep N && vastai destroy ...` sometimes has no effect, so always use the watchdog. If you destroy manually, set a timer, check `vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY`, and if it is still running, destroy again directly with no sleep. See `.agents/skills/vast-instance-teardown/SKILL.md`.
   - **Kaggle instances:** Kaggle Instances (Most of the time): Sleep for 1 minute to finish the agent generation, then stop the shutdown-blocking binary by running `kaggle-ssh-blocker --stop`. Terminal results are still available after instance destruction. Always destroy the instance this way when finish research work. 
