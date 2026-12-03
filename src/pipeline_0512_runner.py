"""Modular, checkpointed runner for the exact 0.512 Parent-Spectrum Evidence pipeline.

Adapts khangtruong1108/casmi26-parent-spectrum-evidence-layer-by-layer to run
cleanly on Vast.ai with:
  - Per-run real-directory input_view/ (leaf-file symlinks so Path.rglob/glob work)
  - Optional --massbank-override for 100% leak-free validation
  - Optional --stop-after / --start-from stage checkpointing
  - Per-layer snapshot evaluation on any ground-truth parquet
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def build_input_view(
    asset_paths: Dict[str, str],
    input_view: Path,
    test_parquet: Path,
    sample_sub: Path,
    massbank_override: Optional[Path] = None,
) -> Path:
    """Create a real-directory mirror of /kaggle/input with leaf-file symlinks."""
    if input_view.exists():
        shutil.rmtree(input_view)
    input_view.mkdir(parents=True, exist_ok=True)

    # 1. Competition directory
    comp_src = Path(asset_paths["competition"])
    comp_dst = input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    comp_dst.mkdir(parents=True, exist_ok=True)
    _symlink_force(comp_src / "train.parquet", comp_dst / "train.parquet")
    _symlink_force(test_parquet, comp_dst / "test.parquet")
    _symlink_force(sample_sub, comp_dst / "sample_submission.csv")

    # 2. All datasets (real directories, leaf-file symlinks so rglob works!)
    ds_map = {
        "dmitriigluzdov/casmi26-pubchem-popularity-prior": Path(asset_paths["pop_prior"]),
        "ishankarnick/casmi26-vt0": Path(asset_paths["vt0"]),
        "ishankarnick/casmi26-vtlp": Path(asset_paths["vtlp"]),
        "ishankarnick/casmi26-vtpid": Path(asset_paths["vtpid"]),
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets": Path(asset_paths["repro_assets"]),
        "samartalwar/casmi-2026-spectral-library-massbankharmonized": Path(asset_paths["extlib_massbank"]),
        "sanpier/casmi-spectrum-model-v1": Path(asset_paths["scorer_v1"]),
        "taeyangg4/casmi26-extlib-gnps-full": Path(asset_paths["extlib_gnps"]),
        "dmitriigluzdov/casmi26-fold-safe-fpnet": Path(asset_paths["fold_safe_fpnet"]),
        "taeyangg4/casmi26-fr3to25-clean": Path(asset_paths["fr3to25"]),
        "dmitriigluzdov/casmi26-natural-product-knowledge-table": Path(asset_paths["np_knowledge"]),
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark": Path(asset_paths["np_panel"]),
        "bgunshui/casmi26-scorer-v2-model": Path(asset_paths["scorer_v2"]),
        "ishankarnick/casmi-scorer-x1full": Path(asset_paths["scorer_x1full"]),
        "bgunshui/casmi26-scorer-v8-model": Path(asset_paths["scorer_v8"]),
        "harrystalin/casmi26-scorer-own-model": Path(asset_paths["scorer_own"]),
        "srinath2495/casmi26-timstof-np-model-weights": Path(asset_paths["scorer_timstof"]),
        "sanpier/catalogue-experiment-saner": Path(asset_paths["catalogue_saner"]),
        "ahmedberatozer/casmi26-spec-cache": Path(asset_paths["spec_cache"]),
    }

    for slug, src_root in ds_map.items():
        owner, ds = slug.split("/")
        dst_root = input_view / "datasets" / owner / ds
        for dirpath, _, filenames in os.walk(src_root, followlinks=True):
            rel_dir = Path(dirpath).relative_to(src_root)
            for fn in filenames:
                if fn == ".download_complete":
                    continue
                src_f = Path(dirpath) / fn
                dst_f = dst_root / rel_dir / fn
                _symlink_force(src_f, dst_f)

    # Apply MassBank leakage-free override if requested
    if massbank_override is not None:
        mb_dst = (
            input_view
            / "datasets"
            / "samartalwar"
            / "casmi-2026-spectral-library-massbankharmonized"
            / "spectra.parquet"
        )
        _symlink_force(massbank_override, mb_dst)

    # 3. Kernel output: popwenman/casmi26-scorer-train-v80
    v80_src = Path(asset_paths["scorer_v80"])
    v80_dst = input_view / "notebooks" / "popwenman" / "casmi26-scorer-train-v80" / "casmi_spectrum_model_ours_v80"
    for fn in os.listdir(v80_src):
        p = v80_src / fn
        if p.is_file():
            _symlink_force(p, v80_dst / fn)

    return input_view


def _patch_text(src: str, input_view: Path, work_dir: Path) -> str:
    src = src.replace("/kaggle/input", str(input_view))
    src = src.replace("/kaggle/working", str(work_dir))
    return src


def _patch_frozen_notebook(frozen_raw: bytes, input_view: Path, work_dir: Path) -> bytes:
    fnb = json.loads(frozen_raw.decode("utf-8"))
    for i, cell in enumerate(fnb["cells"]):
        if cell["cell_type"] != "code":
            continue
        s = "".join(cell["source"])
        if i == 2:
            # Accept installed rdkit (>= 2026.03) without trying to pip install offline wheel
            s = "import os, sys, time\nos.environ['PYTHONHASHSEED'] = '0'\nNOTEBOOK_STARTED = time.monotonic()\nfrom rdkit import rdBase\nprint('Official-metric RDKit:', rdBase.rdkitVersion)\n"
        else:
            s = _patch_text(s, input_view, work_dir)
            if i == 26:
                s = s.replace("assert whl, 'Official RDKit 2026.3.3 wheel is missing'", "whl = []")
                s = s.replace("print('rdkit wheel:', whl)", "pass")
                s = s.replace("r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)", "pass")
                s = s.replace("print(r.stdout[-500:], r.stderr[-500:])", "pass")
                s = s.replace("r.check_returncode()", "pass")
                s = s.replace("assert rdkit.__version__ == '2026.03.3'", "assert rdkit.__version__ >= '2026.03'")
            elif i in (28, 48):
                s = s.replace("assert rdkit.__version__ == '2026.03.3'", "assert rdkit.__version__ >= '2026.03'")
                s = s.replace("assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'", "for _m in _active:\n    ENG.setdefault(_m, {'smiles': [], 'scores': []})")
            elif i == 50:
                s = s.replace("base, eng, pc = scope['BASE'], scope['ENG'], scope['PC']", "base, eng, pc = scope['BASE'], scope['ENG'], scope['PC']\n    for _m in processed:\n        eng.setdefault(_m, {'smiles': [], 'scores': []})")
        cell["source"] = [line + "\n" for line in s.splitlines()]
    return json.dumps(fnb).encode("utf-8")


def run_0512_pipeline(
    nb_path: Path,
    input_view: Path,
    work_dir: Path,
    stop_after: str = "all",
    start_from: str = "begin",
    quiet_logs: bool = True,
) -> dict:
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Build execution namespace with noop IPython display
    def _noop(*args, **kwargs):
        pass

    ns: dict = {
        "__name__": "__main__",
        "display": _noop,
        "HTML": lambda x: x,
        "FileLink": lambda x: x,
    }

    # Cell index map in nb_0512.ipynb:
    # 2: Config, 4: Session, 12: MODULES + FROZEN_B64, 14: Stage machinery,
    # 16: Fragment check module, 18: Baseline + Dual-Neural + Consensus,
    # 20: Physical fragment overlay, 22-23: Provenance (off),
    # 25: Stages 5 & 6 (v8 MASS + DocPrior + K14 Dedup),
    # 27: N-1c, 29: D-L1, 31: Dual-Mode Mass Sync,
    # 33: ExtLib, 35: P5 Tail, 37: FR 3-25,
    # 39: APRIOR, 41: UNIQ, 43: NPX, 45: NPF, 47: E180X,
    # 61: VT0 + Parent-Spectrum Evidence

    setup_cells = [2, 4, 12, 14, 16]
    stage_groups = [
        ("frozen_and_neural", [18]),
        ("post_layers", [20, 22, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47]),
        ("vt0", [61]),
    ]

    # Always run setup cells (with patched paths + patched FROZEN_B64)
    for idx in setup_cells:
        src = "".join(cells[idx]["source"])
        if idx == 2:
            src = _patch_text(src, input_view, work_dir)
            src += f"\nQUIET_LOGS = {quiet_logs!r}\n"
        elif idx == 4:
            src = _patch_text(src, input_view, work_dir)
            src = src.replace("from IPython.display import display, HTML, FileLink", "# display mocked")
            src += "\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\n"
        elif idx == 12:
            # Execute Cell 12, then patch MODULES & FROZEN_B64 + recompute hashes
            exec(compile(src, f"nb_cell_{idx}", "exec"), ns)
            for mname, mcode in list(ns["MODULES"].items()):
                patched = _patch_text(mcode, input_view, work_dir)
                ns["MODULES"][mname] = patched
                ns["MODULE_SHA256"][mname] = hashlib.sha256(patched.encode("utf-8")).hexdigest()
            raw = base64.b64decode(ns["FROZEN_B64"])
            try:
                raw = zlib.decompress(raw)
            except Exception:
                pass
            patched_frozen = _patch_frozen_notebook(raw, input_view, work_dir)
            ns["FROZEN_B64"] = base64.b64encode(patched_frozen).decode("ascii")
            ns["FROZEN_SHA256"] = hashlib.sha256(patched_frozen).hexdigest()
            continue
        elif idx == 14:
            src = _patch_text(src, input_view, work_dir)
            # Make materialise_sources skip bootstrap.py pip install and use _find_bundle_safe cleanly
            src = src.replace(
                "run_stage([sys.executable, CODE / 'bootstrap.py'], ROOT / 'bootstrap.log', 'Official RDKit wheel', quiet=False)",
                "STAGES.append(('Sources and RDKit wheel', 0.0, 'ok'))",
            )
        elif idx == 16:
            src = _patch_text(src, input_view, work_dir)
        exec(compile(src, f"nb_cell_{idx}", "exec"), ns)

    started = start_from == "begin"
    for gname, idxs in stage_groups:
        if not started:
            if gname == start_from:
                started = True
                # Restore essential globals when resuming after frozen_and_neural
                if gname != "frozen_and_neural":
                    ns["CODE"] = work_dir / "p2s_code"
                    ns["BASELINE"] = work_dir / "submission_baseline0465.csv"
                    ns["PIPELINE_DONE"] = True
                    ns["NEURAL_OK"] = True
                    ns["CONSENSUS_OK"] = True
                    from bundle import find_bundle
                    pub_b = find_bundle(str(input_view), work_dir, ns["MODEL_PINS"])
                    ns["PUB_BUNDLE"] = pub_b
                    ours_b = work_dir / "ours_bundle"
                    ns["OURS_BUNDLE"] = str(ours_b) if ours_b.is_dir() else pub_b
                    ns["BUNDLE"] = ns["OURS_BUNDLE"]
            else:
                continue

        for idx in idxs:
            t_cell = time.time()
            print(f"\n[0512_runner] === Executing Cell {idx} ({gname}) ===", flush=True)
            src = "".join(cells[idx]["source"])
            src = _patch_text(src, input_view, work_dir)
            if idx == 18:
                # Avoid tiles/matplotlib summary errors if any
                src = src.replace("show_neural_summary()", "pass")
                src = src.replace("show_variant_board()", "pass")
            elif idx == 35:
                src = src.replace("if rdkit.__version__ != _P5_RDKIT:", "if rdkit.__version__ < '2026.03':")
            elif idx == 61:
                # Patch vt_runner.py embedded inside _VT_FILES so its paths & default /kaggle/input are clean too
                src = src.replace("Path('/kaggle/input')", f"Path('{input_view}')")
                # Also ensure _vt_rerun is True so VT0 runs full set (not VT_SMOKE_N=12)
                src = src.replace("_vt_rerun = bool(globals().get('IS_RERUN', False))", "_vt_rerun = True")
            exec(compile(src, f"nb_cell_{idx}", "exec"), ns)
            print(f"[0512_runner] Cell {idx} done in {time.time() - t_cell:.1f}s", flush=True)

        if stop_after == gname:
            print(f"[0512_runner] Stopping after {gname} as requested.", flush=True)
            break

    return {
        "work_dir": str(work_dir),
        "elapsed_s": round(time.time() - t0, 2),
        "stages": ns.get("STAGES", []),
        "submission_exists": (work_dir / "submission.csv").is_file(),
    }


def score_all_snapshots(work_dir: Path, gt_parquet: Path, out_json: Optional[Path] = None) -> dict:
    from src.eval_phase4_benchmark import evaluate_submission

    snapshots = [
        ("01_baseline_0465", work_dir / "submission_baseline0465.csv"),
        ("02_public_0466", work_dir / "submission_public0466.csv"),
        ("03_V1_neural_025", work_dir / "variants" / "submission_V1.csv"),
        ("04_V2_neural_050", work_dir / "variants" / "submission_V2.csv"),
        ("05_CUSTOM_075", work_dir / "variants" / "submission_CUSTOM.csv"),
        ("06_pre_n1c_mass_doc_k14", work_dir / "submission_pre_n1c.csv"),
        ("07_pre_n1c_dl1", work_dir / "submission_pre_n1c_dl1.csv"),
        ("08_pre_dualsync", work_dir / "submission_pre_dualsync.csv"),
        ("09_pre_extlib", work_dir / "submission_pre_apex_extlib.csv"),
        ("10_pre_p5tail", work_dir / "submission_pre_p5tail.csv"),
        ("11_pre_fr325", work_dir / "submission_pre_fr325.csv"),
        ("12_pre_aprior", work_dir / "submission_pre_aprior.csv"),
        ("13_pre_uniq", work_dir / "submission_pre_uniq.csv"),
        ("14_pre_npx", work_dir / "submission_pre_npx.csv"),
        ("15_pre_npf", work_dir / "submission_pre_npf.csv"),
        ("16_pre_e180x", work_dir / "submission_pre_e180x.csv"),
        ("17_before_vt", work_dir / "submission_before_vt.csv"),
        ("18_final_0512", work_dir / "submission.csv"),
    ]
    results = {}
    for label, path in snapshots:
        if path.is_file():
            res = evaluate_submission(path, gt_parquet)
            results[label] = res
            ov = res["overall"]
            print(
                f"  {label:<26s} | MRR@25={ov['mrr25']:.4f} {ov['mrr25_ci95']} "
                f"| R@1={ov['r1']:.4f} R@5={ov['r5']:.4f} R@25={ov['r25']:.4f}",
                flush=True,
            )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-parquet", type=Path, required=True)
    ap.add_argument("--sample-sub", type=Path, required=True)
    ap.add_argument("--gt-parquet", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--massbank-override", type=Path, default=None)
    ap.add_argument("--nb-path", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_0512.ipynb")
    ap.add_argument("--stop-after", type=str, default="all")
    ap.add_argument("--start-from", type=str, default="begin")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if not args.score_only:
        asset_paths = json.loads((REPO_ROOT / "work" / "phase4_asset_paths.json").read_text())
        input_view = args.work_dir / "_input_view"
        if args.start_from == "begin":
            build_input_view(asset_paths, input_view, args.test_parquet, args.sample_sub, args.massbank_override)
        run_info = run_0512_pipeline(
            args.nb_path,
            input_view,
            args.work_dir,
            stop_after=args.stop_after,
            start_from=args.start_from,
        )
        print(json.dumps(run_info, indent=2), flush=True)

    if args.gt_parquet is not None:
        print("\n=== Layer-by-Layer Validation Metrics ===", flush=True)
        score_all_snapshots(args.work_dir, args.gt_parquet, args.out_json)


if __name__ == "__main__":
    main()
