"""Verify submission.ipynb end-to-end offline on smoke24 AND late-stage N=271 parity against P5_CombF."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import os
import shutil
import sys
import time
from pathlib import Path

import nbformat
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase5_suite import evaluate_phase5, paired_compare
from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pipeline_0524_runner import _patch_frozen_notebook, _patch_text, build_input_view


def _patch_runtime_cell_for_local(src: str, input_view: Path, wd: Path) -> str:
    """In-memory path & local-RDKit adaptation matching local harness (never edits submission.ipynb on disk)."""
    s = _patch_text(src, input_view, wd)
    s = s.replace("from IPython.display import display, HTML, FileLink", "# mocked")
    s = s.replace("assert rdkit.__version__ == '2026.03.3'", "assert rdkit.__version__ >= '2026.03'")
    s = s.replace("if rdkit.__version__ != _P5_RDKIT:", "if rdkit.__version__ < '2026.03':")
    s = s.replace("show_neural_summary()", "pass")
    s = s.replace("show_variant_board()", "pass")
    return s


def run_smoke24_e2e(nb_path: Path, asset_paths: dict, gpu_log: Path) -> dict:
    wd = (REPO_ROOT / "work" / "smoke24_final_nb").resolve()
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)

    bench_dir = REPO_ROOT / "work" / "phase5_bench"
    input_view = build_input_view(
        asset_paths=asset_paths,
        input_view=wd / "_input_view",
        test_parquet=bench_dir / "smoke24_test.parquet",
        sample_sub=bench_dir / "smoke24_sample_submission.csv",
        massbank_override=bench_dir / "massbank_no_val" / "spectra.parquet",
    )

    nb = nbformat.read(nb_path, as_version=4)
    ns: dict = {
        "__name__": "__main__",
        "display": lambda *a, **k: None,
        "HTML": lambda x: x,
        "FileLink": lambda x: x,
    }

    t0 = time.time()
    executed_cells = 0
    with GPUMonitor(gpu_log, interval_sec=2):
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            src = cell.source
            # Cell 1 preflight: verify input_view datasets & skip pip install if offline RDKit >= 2026.03 already present
            if "REQUIRED_SOURCES" in src:
                s = _patch_text(src, input_view, wd)
                s = s.replace(
                    "if installed.replace('.03.', '.3.') == '2026.3.3':",
                    "if installed >= '2026.03':",
                )
                exec(compile(s, f"smoke_cell_{idx}", "exec"), ns)
                executed_cells += 1
                continue

            # Cell 4 (MODULES_LZ_B85 / FROZEN_LZ_B85): patch paths inside frozen & modules cleanly in memory
            if "FROZEN_LZ_B85" in src:
                exec(compile(src, f"smoke_cell_{idx}", "exec"), ns)
                for mname, mcode in list(ns["MODULES"].items()):
                    patched = _patch_text(mcode, input_view, wd)
                    ns["MODULES"][mname] = patched
                    ns["MODULE_SHA256"][mname] = hashlib.sha256(patched.encode("utf-8")).hexdigest()
                frozen_raw = lzma.decompress(base64.b85decode(ns["FROZEN_LZ_B85"]))
                patched_frozen = _patch_frozen_notebook(frozen_raw, input_view, wd)
                ns["FROZEN_LZ_B85"] = base64.b85encode(lzma.compress(patched_frozen, preset=1)).decode("ascii")
                ns["FROZEN_SHA256"] = hashlib.sha256(patched_frozen).hexdigest()
                executed_cells += 1
                continue

            # Cell 5 (materialise_sources): skip redundant pip wheel call locally
            if "def materialise_sources(" in src:
                s = _patch_runtime_cell_for_local(src, input_view, wd)
                s = s.replace(
                    "run_stage([sys.executable, CODE / 'bootstrap.py'], ROOT / 'bootstrap.log', 'Official RDKit wheel', quiet=False)",
                    "STAGES.append(('Sources and RDKit wheel', 0.0, 'ok'))",
                )
                exec(compile(s, f"smoke_cell_{idx}", "exec"), ns)
                executed_cells += 1
                continue

            s = _patch_runtime_cell_for_local(src, input_view, wd)
            if "QUIET_LOGS" in s and "COMMIT_MODE" in s:
                s += "\nQUIET_LOGS = True\n"
            if "def table_html(" in s:
                s += "\nIS_RERUN = True\nRUN_PIPELINE = True\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\n"
            print(f"[smoke24_nb] Executing cell {idx}...", flush=True)
            exec(compile(s, f"smoke_cell_{idx}", "exec"), ns)
            executed_cells += 1

    elapsed = round(time.time() - t0, 2)
    sub_csv = wd / "submission.csv"
    assert sub_csv.is_file(), "smoke24 submission.csv was not produced"

    # Run official verify_submission checks
    import subprocess
    sample_csv = bench_dir / "smoke24_sample_submission.csv"
    chk = subprocess.run(
        [sys.executable, "-m", "src.verify_submission", "--submission", str(sub_csv), "--sample", str(sample_csv)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    print(chk.stdout.strip(), flush=True)

    # Evaluate smoke24 MRR@25 + update telemetry
    ev = evaluate_phase5(sub_csv, bench_dir / "smoke24_ground_truth.parquet")
    telem = summarize_gpu_log(gpu_log)
    summary_p = REPO_ROOT / "results" / "gpu_telemetry_summary.json"
    all_t = json.loads(summary_p.read_text()) if summary_p.is_file() else {}
    all_t["phase5_final_nb_smoke24"] = telem
    summary_p.write_text(json.dumps(all_t, indent=2) + "\n")

    res = {
        "notebook": str(nb_path),
        "notebook_bytes": nb_path.stat().st_size,
        "mode": "smoke24_offline_e2e",
        "executed_code_cells": executed_cells,
        "elapsed_s": elapsed,
        "verify_submission_stdout": chk.stdout.strip(),
        "eval_smoke24": ev,
        "gpu_telemetry": telem,
    }
    (REPO_ROOT / "results" / "submission_smoke_test.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[smoke24_nb] DONE in {elapsed:.1f}s | val_all={ev['val_all']['mrr25']:.4f} | true_np={ev['val_true_np']['mrr25']:.4f}",
        flush=True,
    )
    return res


def run_parity271_late(nb_path: Path, gpu_log: Path) -> dict:
    """Execute the late-stage cells of submission.ipynb verbatim on N=271 pre_overlay state and compare with P5_CombF."""
    base = REPO_ROOT / "work" / "full271_0524"
    wd = (REPO_ROOT / "work" / "full271_nb_parity").resolve()
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)

    os.symlink(base / "_input_view", wd / "_input_view")
    os.symlink(base / "ice_site", wd / "ice_site")
    for fn in (
        "submission_pre_overlay.csv",
        "submission_pre_apex_extlib.csv",
        "submission_pre_uniq.csv",
        "submission_before_vt.csv",
        "frozen_candidate_evidence.parquet",
        "analog_cands.json",
        "frag_rescore.py",
    ):
        shutil.copyfile(base / fn, wd / fn)
    shutil.copyfile(wd / "submission_pre_overlay.csv", wd / "submission.csv")
    shutil.copytree(base / "analog_src", wd / "analog_src", dirs_exist_ok=True)
    shutil.copytree(base / "_v66ag_public_analog_input", wd / "_v66ag_public_analog_input", dirs_exist_ok=True)

    nb = nbformat.read(nb_path, as_version=4)
    input_view = wd / "_input_view"
    ns: dict = {
        "__name__": "__main__",
        "display": lambda *a, **k: None,
        "HTML": lambda x: x,
        "FileLink": lambda x: x,
    }
    t0 = time.time()
    # Run Config (cell 2), Session (cell 3), and last 5 code cells (Snapshot+Weak, Overlay, AN2, ICE+GL+frag, Postflight)
    code_idxs = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    target_idxs = [code_idxs[1], code_idxs[2]] + code_idxs[-5:]
    with GPUMonitor(gpu_log, interval_sec=2):
        for idx in target_idxs:
            s = _patch_runtime_cell_for_local(nb.cells[idx].source, input_view, wd)
            if "def table_html(" in s:
                s += "\nIS_RERUN = True\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\n"
            print(f"[parity271_nb] Executing cell {idx}...", flush=True)
            exec(compile(s, f"parity_cell_{idx}", "exec"), ns)

    elapsed = round(time.time() - t0, 2)
    gt = REPO_ROOT / "work" / "phase5_bench" / "ext_unseen_ground_truth.parquet"
    ref_csv = base / "final_stack" / "P5_CombF_weakKeep1_nonweakSrcAgree_icegl_fragUncov025.csv"
    xu_csv = base / "submission.csv"
    sub_csv = wd / "submission.csv"

    ev = evaluate_phase5(sub_csv, gt)
    pb_ref = paired_compare(sub_csv, ref_csv, gt, n_boot=2000)
    pb_xu = paired_compare(sub_csv, xu_csv, gt, n_boot=2000)

    telem = summarize_gpu_log(gpu_log)
    summary_p = REPO_ROOT / "results" / "gpu_telemetry_summary.json"
    all_t = json.loads(summary_p.read_text()) if summary_p.is_file() else {}
    all_t["phase5_final_nb_parity271_late"] = telem
    summary_p.write_text(json.dumps(all_t, indent=2) + "\n")

    out = {
        "elapsed_s": elapsed,
        "eval": ev,
        "paired_vs_P5_CombF": pb_ref,
        "paired_vs_xuchentao_0524": pb_xu,
    }
    (wd / "parity271_results.json").write_text(json.dumps(out, indent=2) + "\n")
    diff = abs(pb_ref["val_all"]["delta"])
    print(
        f"[parity271_nb] val_all={ev['val_all']['mrr25']:.4f} (diff vs P5_CombF={pb_ref['val_all']['delta']:+.4f}, vs_xu={pb_xu['val_all']['delta']:+.4f} p={pb_xu['val_all']['p_le_0']:.4f})"
        f" | true_np={ev['val_true_np']['mrr25']:.4f}",
        flush=True,
    )
    assert diff <= 0.001, f"Parity check exceeded tolerance: {diff}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb-path", type=Path, default=REPO_ROOT / "submission.ipynb")
    ap.add_argument("--mode", choices=["smoke24", "parity271", "both"], required=True)
    args = ap.parse_args()

    nb_path = args.nb_path.resolve()
    asset_paths = json.loads((REPO_ROOT / "work" / "phase5_asset_paths.json").read_text())
    if args.mode in ("smoke24", "both"):
        run_smoke24_e2e(nb_path, asset_paths, REPO_ROOT / "work" / "logs" / "gpu_final_nb_smoke24.csv")
    if args.mode in ("parity271", "both"):
        run_parity271_late(nb_path, REPO_ROOT / "work" / "logs" / "gpu_final_nb_parity271.csv")


if __name__ == "__main__":
    main()
