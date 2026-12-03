"""Phase 3 cached ablation driver for ext_unseen_300 (271 zero-overlap molecules).

Reuses frozen Stage 1 artifacts from work/p4_full_0512 via symlinks so each
neural blend, post-layer audit, VT0+PS+, V66AG Analog, vt_tail_restore,
Formula-Consensus Overlay, and Guarded ICE+GL experiment runs in seconds/minutes.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase4_benchmark import evaluate_submission
from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pipeline_0512_runner import _patch_text, build_input_view

NB_0512 = REPO_ROOT / "work" / "ref_notebooks" / "nb_0512.ipynb"
NB_0520 = REPO_ROOT / "work" / "ref_notebooks" / "nb_0520_kozy.ipynb"
NB_DENNIS = REPO_ROOT / "work" / "ref_notebooks" / "nb_dennis_tail.ipynb"
EVAL_DIR = REPO_ROOT / "work" / "phase4_eval"
DEFAULT_TEST = EVAL_DIR / "ext_unseen_test.parquet"
DEFAULT_SAMPLE = EVAL_DIR / "ext_unseen_sample_submission.csv"
DEFAULT_GT = EVAL_DIR / "ext_unseen_ground_truth.parquet"
DEFAULT_MB = EVAL_DIR / "massbank_no_val" / "spectra.parquet"


def _symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def _z_norm(s: pd.Series) -> pd.Series:
    g = s.groupby(level=0)
    return (s - g.transform("mean")) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)


def _verify_and_eval(sub_csv: Path, sample_csv: Path, gt_parquet: Path, label: str) -> dict:
    vrc = subprocess.call(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "verify_submission.py"),
            "--submission",
            str(sub_csv),
            "--sample",
            str(sample_csv),
        ]
    )
    if vrc != 0:
        raise RuntimeError(f"verify_submission failed for {sub_csv}")
    res = evaluate_submission(sub_csv, gt_parquet)
    ov = res["overall"]
    np_m = res.get("cohorts", {}).get("ext_unseen_np", {})
    print(
        f"[eval] {label:<32s} | MRR@25={ov['mrr25']:.4f} {ov['mrr25_ci95']} "
        f"| R@1={ov['r1']:.4f} R@5={ov['r5']:.4f} R@25={ov['r25']:.4f} "
        f"| NP={np_m.get('mrr25', 0):.4f}",
        flush=True,
    )
    return res


def cmd_score_vnext(args: argparse.Namespace) -> None:
    base_work = args.base_work
    p2s_code = base_work / "p2s_code"
    ev = base_work / "frozen_candidate_evidence.parquet"
    out_ev = base_work / "outsider_evidence.parquet"
    q_spec = base_work / "effective_query_spectra.parquet"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    log_csv = out_dir / f"gpu_score_{args.tag}.csv"
    t0 = time.time()
    with GPUMonitor(log_csv, interval_sec=5):
        subprocess.check_call(
            [
                sys.executable,
                str(p2s_code / "neural_scores.py"),
                str(args.bundle),
                args.ckpt,
                str(ev),
                str(q_spec),
                str(out_dir / f"neural_{args.tag}.parquet"),
                "cuda",
            ]
        )
        subprocess.check_call(
            [
                sys.executable,
                str(p2s_code / "neural_scores.py"),
                str(args.bundle),
                args.ckpt,
                str(out_ev),
                str(q_spec),
                str(out_dir / f"outsider_{args.tag}.parquet"),
                "cuda",
            ]
        )
    gpu_sum = summarize_gpu_log(log_csv)
    print(
        f"[score-vnext] {args.tag} done in {time.time()-t0:.1f}s | gpu={json.dumps(gpu_sum)}",
        flush=True,
    )


def _blend_parquets(sources: List[tuple[Path, float]], out_path: Path) -> None:
    base_df = pd.read_parquet(sources[0][0]).set_index(["molecule_id", "smiles"])
    total_w = sum(w for _, w in sources)
    score_acc = np.zeros(len(base_df), dtype=np.float64)
    cos_acc = np.zeros(len(base_df), dtype=np.float64)
    fp_acc = np.zeros(len(base_df), dtype=np.float64)
    std_acc = np.zeros(len(base_df), dtype=np.float64)
    ok_acc = np.ones(len(base_df), dtype=bool)
    for p, w in sources:
        wn = w / total_w
        df = pd.read_parquet(p).set_index(["molecule_id", "smiles"]).reindex(base_df.index)
        sc = _z_norm(df["neural_score"].astype(float).fillna(0.0)).to_numpy()
        score_acc += wn * sc
        cos_acc += wn * df["neural_cos"].astype(float).fillna(0.0).to_numpy()
        fp_acc += wn * df["neural_fp"].astype(float).fillna(0.0).to_numpy()
        std_acc += wn * df["neural_std"].astype(float).fillna(0.0).to_numpy()
        ok_acc &= df["neural_ok"].fillna(False).astype(bool).to_numpy()
    out = base_df.copy()
    out["neural_score"] = score_acc
    out["neural_cos"] = cos_acc
    out["neural_fp"] = fp_acc
    out["neural_std"] = std_acc
    out["neural_ok"] = ok_acc
    out.reset_index().to_parquet(out_path, index=False)


def _init_nb_ns(work_dir: Path, input_view: Path) -> tuple[dict, list]:
    nb = json.loads(NB_0512.read_text(encoding="utf-8"))
    cells = nb["cells"]
    def _noop(*a, **k):
        pass
    ns: dict = {"__name__": "__main__", "display": _noop, "HTML": lambda x: x, "FileLink": lambda x: x}
    for idx in [2, 4, 12, 14, 16]:
        src = "".join(cells[idx]["source"])
        if idx == 2:
            src = _patch_text(src, input_view, work_dir) + "\nQUIET_LOGS = True\n"
        elif idx == 4:
            src = _patch_text(src, input_view, work_dir)
            src = src.replace("from IPython.display import display, HTML, FileLink", "# mocked")
            src += "\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\n"
        elif idx == 12:
            exec(compile(src, f"nb_{idx}", "exec"), ns)
            for mname, mcode in list(ns["MODULES"].items()):
                ns["MODULES"][mname] = _patch_text(mcode, input_view, work_dir)
            continue
        else:
            src = _patch_text(src, input_view, work_dir)
        exec(compile(src, f"nb_{idx}", "exec"), ns)
    return ns, cells


def cmd_blend_post(args: argparse.Namespace) -> None:
    base_work = args.base_work
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    input_view = base_work / "_input_view"

    # Symlink needed cached Stage 1 files
    for fname in [
        "p2s_code",
        "ours_bundle",
        "frozen_candidate_evidence.parquet",
        "outsider_evidence.parquet",
        "effective_query_spectra.parquet",
        "submission_baseline0465.csv",
        "submission_public0466.csv",
        "p5tail_e1.json",
        "e004_candidate_inputs.json",
    ]:
        src = base_work / fname
        if src.exists():
            _symlink_force(src, work_dir / fname)

    # Parse weight spec: tag=w,tag=w,...
    # Supported tags: v1 (public), v80 (ours), va (vnext_a), vb (vnext_b)
    tag_map = {
        "v1": (base_work / "neural_public.parquet", base_work / "outsider_public.parquet"),
        "v80": (base_work / "neural_ours.parquet", base_work / "outsider_ours.parquet"),
        "va": (args.scores_dir / "neural_vnext_a.parquet", args.scores_dir / "outsider_vnext_a.parquet"),
        "vb": (args.scores_dir / "neural_vnext_b.parquet", args.scores_dir / "outsider_vnext_b.parquet"),
    }
    in_specs, out_specs = [], []
    for item in args.weights.split(","):
        t, w = item.split("=")
        wf = float(w)
        if wf > 0:
            p_in, p_out = tag_map[t.strip()]
            in_specs.append((p_in, wf))
            out_specs.append((p_out, wf))

    _blend_parquets(in_specs, work_dir / "neural_candidate_features.parquet")
    _blend_parquets(out_specs, work_dir / "outsider_neural_features.parquet")

    ns, cells = _init_nb_ns(work_dir, input_view)
    ns["CODE"] = work_dir / "p2s_code"
    ns["BASELINE"] = work_dir / "submission_baseline0465.csv"
    ns["SAMPLE_IDS"] = pd.read_csv(args.sample_sub, dtype=str, keep_default_na=False)["molecule_id"].tolist()
    ns["PIPELINE_DONE"] = True
    ns["NEURAL_OK"] = True
    ns["OUTSIDERS_OK"] = True
    ns["PUB_BUNDLE"] = str(work_dir / "ours_bundle")
    ns["OURS_BUNDLE"] = str(work_dir / "ours_bundle")
    ns["BUNDLE"] = ns["OURS_BUNDLE"]
    if str(ns["CODE"]) not in sys.path:
        sys.path.insert(0, str(ns["CODE"]))

    ok, rep, _ = ns["build_consensus"]()
    assert ok, "build_consensus failed"
    ns["CONSENSUS_OK"] = True
    ns["REPORT"] = rep
    chosen = ns["choose_and_submit"]()
    assert chosen == ns["VARIANT"], f"Expected {ns['VARIANT']}, got {chosen}"
    if (work_dir / "variants" / "submission_V2.csv").is_file():
        shutil.copy2(work_dir / "variants" / "submission_V2.csv", work_dir / "submission_control_V2.csv")

    # Apply switch overrides if any (e.g. NPX_RANK1=False)
    for ov in args.override or []:
        k, v = ov.split("=", 1)
        ns[k.strip()] = eval(v)

    post_cells = [20, 22, 23, 25] if args.fast_screen else [20, 22, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47]
    for idx in post_cells:
        src = _patch_text("".join(cells[idx]["source"]), input_view, work_dir)
        if idx == 35:
            src = src.replace("if rdkit.__version__ != _P5_RDKIT:", "if rdkit.__version__ < '2026.03':")
            src = src.replace(
                "    out.unlink(missing_ok=True)",
                "    if out.is_file():\n        return _p5_json.loads(out.read_text(encoding='utf-8'))\n    out.unlink(missing_ok=True)",
            )
        exec(compile(src, f"nb_{idx}", "exec"), ns)

    res_custom = evaluate_submission(work_dir / "variants" / "submission_CUSTOM.csv", args.gt_parquet)
    if args.fast_screen:
        res_post = _verify_and_eval(work_dir / "submission.csv", args.sample_sub, args.gt_parquet, f"{args.label} (post-c25)")
        out = {"label": args.label, "weights": args.weights, "fast_screen": True, "custom_075": res_custom, "post_c25": res_post}
    else:
        shutil.copy2(work_dir / "submission.csv", work_dir / "submission_before_vt.csv")
        res_pre_vt = _verify_and_eval(work_dir / "submission_before_vt.csv", args.sample_sub, args.gt_parquet, args.label)
        out = {
            "label": args.label,
            "weights": args.weights,
            "overrides": args.override or [],
            "custom_075": res_custom,
            "before_vt": res_pre_vt,
        }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n")


def _patch_vt_files(vt_files: dict, ps_mode: str, massbank_path: Path) -> dict:
    vt_core = base64.b64decode(vt_files["vt_core.py"]).decode("utf-8")
    vt_runner = base64.b64decode(vt_files["vt_runner.py"]).decode("utf-8")

    # 1. Dynamic model.py loader in vt_runner.py so vNext-A / vNext-B never fall back to vt_kit_model
    old_block = """            from vt_kit_model import SpectrumCandidateModel
            tn = time.time(); nets = []
            for path, w in NEURAL:
                cdir = os.path.dirname(path)
                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))
                net = SpectrumCandidateModel(kc).to(dev)
                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()
                nets.append((net, kc, float(w)))"""
    new_block = """            import importlib.util as _ilu
            from vt_kit_model import SpectrumCandidateModel as _DefaultSCM
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            tn = time.time(); nets = []
            for _mi, (path, w) in enumerate(NEURAL):
                cdir = os.path.dirname(path)
                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))
                _mpy = os.path.join(cdir, 'model.py')
                if os.path.isfile(_mpy):
                    _sp = _ilu.spec_from_file_location(f'_vt_dyn_model_{_mi}', _mpy)
                    _md = _ilu.module_from_spec(_sp)
                    _sp.loader.exec_module(_md)
                    _cls = _md.SpectrumCandidateModel
                else:
                    _cls = _DefaultSCM
                net = _cls(kc).to(dev)
                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()
                nets.append((net, kc, float(w))); print('vt neural', path, 'w', w, 'cls', _cls.__module__, flush=True)"""
    assert old_block in vt_runner, "Could not locate NEURAL loader block in vt_runner.py"
    vt_runner = vt_runner.replace(old_block, new_block)

    if ps_mode == "expanded":
        # Expand PS_ADD to 6 common positive/negative adducts
        vt_core = vt_core.replace(
            "PS_ADD = ('[M+H]+', '[M-H]-')",
            "PS_ADD = ('[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+', '[M+FA-H]-')",
        )
        # Expand _pk in vt_runner to all pool_meta parents (key = inchikey14) + index extlib_gnps & massbank_no_val
        old_ps_pk = """            _pm = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['pid', 'train_sid'])
            _pm = _pm[_pm.pid.isin(_pids) & _pm.train_sid.notna() & (_pm.train_sid >= 0)]
            _ts = pd.read_parquet(os.path.join(POOL_DIR, 'train_structs.parquet'), columns=['sid', 'inchikey14']).set_index('sid').inchikey14
            _pk = {int(p): _ts.get(int(sd)) for p, sd in zip(_pm.pid.values, _pm.train_sid.values)}; _pk = {p: k for p, k in _pk.items() if isinstance(k, str)}"""
        new_ps_pk = """            _pm = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['pid', 'key'])
            _pm = _pm[_pm.pid.isin(_pids) & _pm.key.notna()]
            _ts = None
            _pk = {int(p): str(k) for p, k in zip(_pm.pid.values, _pm.key.values) if isinstance(k, str) and len(k) == 14}"""
        assert old_ps_pk in vt_runner, "Could not locate _pm/_pk block in vt_runner.py"
        vt_runner = vt_runner.replace(old_ps_pk, new_ps_pk)

        old_ps_loop = """            _lib = {}
            for _key, _rw in _got.items():"""
        extra_sources = f"""            # PS+ extra reference libraries: extlib_gnps + leak-free massbank
            _gnps_dir = {repr(str(Path("/workspace/casmi_assets/casmi26-extlib-gnps-full")))}
            if os.path.isdir(_gnps_dir):
                _gm = pd.read_parquet(os.path.join(_gnps_dir, 'ext_meta.parquet'), columns=['inchikey14', 'adduct', 'precursor_mz'])
                _gmz = np.load(os.path.join(_gnps_dir, 'ext_mz.npy'), mmap_mode='r')
                _gin = np.load(os.path.join(_gnps_dir, 'ext_in.npy'), mmap_mode='r')
                _gmask = _gm['inchikey14'].isin(_want) & _gm['adduct'].isin(vc.PS_ADD)
                for _gi in np.flatnonzero(_gmask.to_numpy()):
                    _ka = (str(_gm['inchikey14'].iat[_gi]), str(_gm['adduct'].iat[_gi]))
                    if len(_got.get(_ka, ())) >= _rows:
                        continue
                    _mz_r = np.asarray(_gmz[_gi]); _in_r = np.asarray(_gin[_gi])
                    _nz = _in_r > 0
                    if _nz.any():
                        _got.setdefault(_ka, []).append((float(_gm['precursor_mz'].iat[_gi]), _mz_r[_nz], np.square(_in_r[_nz])))
            _mb_path = {repr(str(massbank_path))}
            if os.path.isfile(_mb_path):
                for _bt in _pq.ParquetFile(_mb_path).iter_batches(batch_size=100_000, columns=['inchikey', 'adduct', 'precursor_mz', 'mzs', 'intensities']):
                    _ik = [str(s)[:14] for s in _bt.column('inchikey').to_pylist()]
                    _ad = _bt.column('adduct').to_pylist()
                    _hit = [j for j in range(len(_ik)) if _ad[j] in vc.PS_ADD and _ik[j] in _want and len(_got.get((_ik[j], _ad[j]), ())) < _rows]
                    if _hit:
                        _pm_l = _bt.column('precursor_mz').to_pylist(); _mz_l = _bt.column('mzs').to_pylist(); _it_l = _bt.column('intensities').to_pylist()
                        for j in _hit:
                            _got.setdefault((_ik[j], _ad[j]), []).append((float(_pm_l[j]), _mz_l[j], _it_l[j]))
            _lib = {{}}
            for _key, _rw in _got.items():"""
        assert old_ps_loop in vt_runner, "Could not locate _lib loop in vt_runner.py"
        vt_runner = vt_runner.replace(old_ps_loop, extra_sources)

    out = dict(vt_files)
    out["vt_core.py"] = base64.b64encode(vt_core.encode("utf-8")).decode("ascii")
    out["vt_runner.py"] = base64.b64encode(vt_runner.encode("utf-8")).decode("ascii")
    return out


def cmd_vt0(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    base_work = args.base_work
    input_view = base_work / "_input_view"

    # Link submission_before_vt.csv and needed files from base_work
    shutil.copy2(base_work / "submission_before_vt.csv", work_dir / "submission.csv")
    for fname in ["frozen_candidate_evidence.parquet", "submission_pre_apex_extlib.csv", "submission_public0466.csv"]:
        if (base_work / fname).is_file():
            _symlink_force(base_work / fname, work_dir / fname)

    ns, cells = _init_nb_ns(work_dir, input_view)
    ns["OURS_BUNDLE"] = str(args.ours_bundle)
    c61 = _patch_text("".join(cells[61]["source"]), input_view, work_dir)
    c61 = c61.replace("Path('/kaggle/input')", f"Path('{input_view}')")
    c61 = c61.replace("_vt_rerun = bool(globals().get('IS_RERUN', False))", "_vt_rerun = True")
    c61 = c61.replace("_vt_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))", "_vt_rerun = True")

    # Execute up to _VT_FILES, patch vt_core/vt_runner, then run overlay
    exec(compile(c61, "nb_61_base", "exec"), ns)
    # Wait: executing c61 directly would run _vt_overlay immediately with defaults!
    # Instead, let's re-run cleanly by stripping the trailing auto-run and overriding VT_CFG/VT_RULE/_VT_FILES.
    raise RuntimeError("Use _run_vt0_clean")


def run_vt0_clean(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    base_work = args.base_work
    input_view = base_work / "_input_view"

    shutil.copy2(base_work / "submission_before_vt.csv", work_dir / "submission.csv")
    for fname in ["frozen_candidate_evidence.parquet", "submission_pre_apex_extlib.csv", "submission_public0466.csv"]:
        if (base_work / fname).is_file():
            _symlink_force(base_work / fname, work_dir / fname)

    ns, cells = _init_nb_ns(work_dir, input_view)
    ns["OURS_BUNDLE"] = str(args.ours_bundle)
    c61 = _patch_text("".join(cells[61]["source"]), input_view, work_dir)
    c61 = c61.replace("Path('/kaggle/input')", f"Path('{input_view}')")
    marker = "_vt_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))"
    head, _ = c61.split(marker, 1)
    exec(compile(head, "nb_61_defs", "exec"), ns)

    ns["_VT_FILES"] = _patch_vt_files(ns["_VT_FILES"], args.ps_mode, args.massbank_override)
    if args.vt_neural_json:
        ns["VT_CFG"]["NEURAL"] = json.loads(args.vt_neural_json)
    if args.ps_w is not None and ns["VT_CFG"].get("PS"):
        ns["VT_CFG"]["PS"]["w"] = float(args.ps_w)
    if args.fill_json is not None:
        ns["VT_RULE"]["fill"] = json.loads(args.fill_json)

    log_csv = work_dir / "gpu_vt0.csv"
    t0 = time.time()
    with GPUMonitor(log_csv, interval_sec=5):
        ns["_vt_overlay"](True)
    gpu_sum = summarize_gpu_log(log_csv)
    res = _verify_and_eval(work_dir / "submission.csv", args.sample_sub, args.gt_parquet, args.label)
    out = {"label": args.label, "elapsed_s": round(time.time() - t0, 1), "gpu": gpu_sum, "metrics": res}
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n")


def cmd_analog_run(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    input_view = args.base_work / "_input_view"
    nb520 = json.loads(NB_0520.read_text(encoding="utf-8"))

    # Materialize analog_core.py and analog_ranker3.txt from Cell 31
    c31 = _patch_text("".join(nb520["cells"][31]["source"]), input_view, work_dir)
    # Only run Cell 31 payload unpacking for analog_core.py & analog_ranker3.txt (or run whole Cell 31 into work_dir)
    c31_exec = c31.replace("Path('/kaggle/working')", f"Path('{work_dir}')")
    ns: dict = {
        "__name__": "__main__",
        "COMP": input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra",
        "IS_RERUN": True,
        "NB_T0": time.time(),
    }
    exec(compile(c31_exec, "nb520_c31", "exec"), ns)

    # Run Cell 32 (ANALOG_MODE='dump' -> analog_cands.json), disabling SUPPORT_ON
    c32 = _patch_text("".join(nb520["cells"][32]["source"]), input_view, work_dir)
    c32 = c32.replace("'/kaggle/working'", f"'{work_dir}'").replace('"/kaggle/working"', f'"{work_dir}"')
    c32 = c32.replace("os.path.join(work,", f"os.path.join('{work_dir}',")
    c32 = c32.replace("SUPPORT_ON = True", "SUPPORT_ON = False")
    log_csv = work_dir / "gpu_analog.csv"
    t0 = time.time()
    with GPUMonitor(log_csv, interval_sec=5):
        exec(compile(c32, "nb520_c32", "exec"), ns)
    gpu_sum = summarize_gpu_log(log_csv)
    print(f"[analog-run] done in {time.time()-t0:.1f}s | analog_cands exists={(work_dir/'analog_cands.json').is_file()} | gpu={json.dumps(gpu_sum)}", flush=True)
    if not (work_dir / "analog_cands.json").is_file():
        raise RuntimeError("analog_cands.json was not generated")


def cmd_vt_agree(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.vt_work / "submission.csv", work_dir / "submission.csv")
    shutil.copy2(args.vt_work / "submission_before_vt.csv", work_dir / "submission_before_vt.csv")
    _symlink_force(args.vt_work / "vt_lists.json", work_dir / "vt_lists.json")
    _symlink_force(args.vt_work / "vt_channel", work_dir / "vt_channel")
    _symlink_force(args.analog_work / "analog_cands.json", work_dir / "analog_cands.json")

    nb520 = json.loads(NB_0520.read_text(encoding="utf-8"))
    c34 = "".join(nb520["cells"][34]["source"])
    c34_head = c34.split("\nif AGREE_ON:", 1)[0]
    ns = {
        "__name__": "__main__",
        "VT_RULE": json.loads(args.vt_rule_json),
        "AGREE_W": args.agree_w,
        "AGREE_MIN_PRED": args.min_pred,
        "IS_RERUN": True,
    }
    exec(compile(c34_head, "nb520_c34", "exec"), ns)
    ns["_vt_agree"](work=str(work_dir), w=args.agree_w)
    res = _verify_and_eval(work_dir / "submission.csv", args.sample_sub, args.gt_parquet, args.label)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"label": args.label, "agree_w": args.agree_w, "metrics": res}, indent=2) + "\n")


def cmd_tail_restore(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["submission.csv", "submission_before_vt.csv", "vt_lists.json", "frozen_candidate_evidence.parquet"]:
        src = args.vt_work / fname
        if src.is_file():
            shutil.copy2(src, work_dir / fname) if fname == "submission.csv" else _symlink_force(src, work_dir / fname)

    nb_d = json.loads(NB_DENNIS.read_text(encoding="utf-8"))
    c36 = "".join(nb_d["cells"][36]["source"])
    head, _ = c36.split("_variant_receipt =", 1)
    ns = {"__name__": "__main__", "VT_RULE": json.loads(args.vt_rule_json)}
    exec(compile(head, "nb_dennis_c36", "exec"), ns)
    receipt = ns["apply_variant"](work_dir, ns["VT_RULE"], "vt_tail_restore", float(args.k))
    print("[tail-restore]", receipt, flush=True)
    res = _verify_and_eval(work_dir / "submission.csv", args.sample_sub, args.gt_parquet, args.label)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"label": args.label, "k": args.k, "receipt": receipt, "metrics": res}, indent=2) + "\n")


def cmd_overlay(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    sub_csv = work_dir / "submission.csv"
    shutil.copy2(args.in_sub, sub_csv)

    nb520 = json.loads(NB_0520.read_text(encoding="utf-8"))
    c35 = "".join(nb520["cells"][35]["source"])
    head, _ = c35.split("print(apply_overlay(", 1)
    ns = {"__name__": "__main__"}
    exec(compile(head, "nb520_c35", "exec"), ns)

    # Patch scale if requested
    if args.scale != 1.35:
        src_mod = head.replace("evidence_order(rows,masses.get(mid),mode,1.35)", f"evidence_order(rows,masses.get(mid),mode,{args.scale})")
        exec(compile(src_mod, "nb520_c35_scale", "exec"), ns)

    input_view = args.base_work / "_input_view"
    comp = input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    diag = ns["apply_overlay"](args.mode, sub_csv, comp, input_view)
    print("[overlay]", diag, flush=True)
    res = _verify_and_eval(sub_csv, args.sample_sub, args.gt_parquet, args.label)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"label": args.label, "mode": args.mode, "scale": args.scale, "diag": diag, "metrics": res}, indent=2) + "\n")


def cmd_icegl(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.in_sub, work_dir / "submission.csv")
    input_view = args.base_work / "_input_view"
    ice_site = REPO_ROOT / "work" / "ice_site"
    ice_site.mkdir(parents=True, exist_ok=True)

    nb520 = json.loads(NB_0520.read_text(encoding="utf-8"))
    c36 = "".join(nb520["cells"][36]["source"])
    c36 = c36.replace("/kaggle/working/ice_site", str(ice_site))
    c36 = c36.replace("/kaggle/working", str(work_dir))
    c36 = c36.replace("/kaggle/input", str(input_view))
    c36 = c36.replace("bool(globals().get('IS_RERUN'))", "True")

    ns = {"__name__": "__main__", "COMP": input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra", "IS_RERUN": True, "NB_T0": time.time()}
    log_csv = work_dir / "gpu_icegl.csv"
    t0 = time.time()
    with GPUMonitor(log_csv, interval_sec=5):
        exec(compile(c36, "nb520_c36", "exec"), ns)
    gpu_sum = summarize_gpu_log(log_csv)
    print("[icegl]", ns.get("_FW"), f"elapsed={time.time()-t0:.1f}s", flush=True)
    res = _verify_and_eval(work_dir / "submission.csv", args.sample_sub, args.gt_parquet, args.label)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"label": args.label, "fw": ns.get("_FW"), "gpu": gpu_sum, "metrics": res}, indent=2, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("score-vnext")
    p1.add_argument("--base-work", type=Path, required=True)
    p1.add_argument("--bundle", type=Path, required=True)
    p1.add_argument("--ckpt", type=str, default="final_model.pt")
    p1.add_argument("--tag", type=str, required=True)
    p1.add_argument("--out-dir", type=Path, required=True)

    p2 = sub.add_parser("blend-post")
    p2.add_argument("--base-work", type=Path, required=True)
    p2.add_argument("--scores-dir", type=Path, required=True)
    p2.add_argument("--work-dir", type=Path, required=True)
    p2.add_argument("--weights", type=str, required=True)
    p2.add_argument("--label", type=str, required=True)
    p2.add_argument("--override", action="append", default=[])
    p2.add_argument("--fast-screen", action="store_true")
    p2.add_argument("--sample-sub", type=Path, default=DEFAULT_SAMPLE)
    p2.add_argument("--gt-parquet", type=Path, default=DEFAULT_GT)
    p2.add_argument("--out-json", type=Path, default=None)

    p3 = sub.add_parser("vt0")
    p3.add_argument("--base-work", type=Path, required=True)
    p3.add_argument("--work-dir", type=Path, required=True)
    p3.add_argument("--ours-bundle", type=Path, required=True)
    p3.add_argument("--vt-neural-json", type=str, default=None)
    p3.add_argument("--ps-mode", type=str, default="baseline", choices=["baseline", "expanded"])
    p3.add_argument("--ps-w", type=float, default=None)
    p3.add_argument("--fill-json", type=str, default=None)
    p3.add_argument("--massbank-override", type=Path, default=DEFAULT_MB)
    p3.add_argument("--label", type=str, required=True)
    p3.add_argument("--sample-sub", type=Path, default=DEFAULT_SAMPLE)
    p3.add_argument("--gt-parquet", type=Path, default=DEFAULT_GT)
    p3.add_argument("--out-json", type=Path, default=None)

    p4 = sub.add_parser("analog-run")
    p4.add_argument("--base-work", type=Path, required=True)
    p4.add_argument("--work-dir", type=Path, required=True)

    p5 = sub.add_parser("vt-agree")
    p5.add_argument("--vt-work", type=Path, required=True)
    p5.add_argument("--analog-work", type=Path, required=True)
    p5.add_argument("--work-dir", type=Path, required=True)
    p5.add_argument("--agree-w", type=float, default=0.5)
    p5.add_argument("--min-pred", type=float, default=-1.0)
    p5.add_argument("--vt-rule-json", type=str, default='{"mode":"score","c":1.0,"c1":1.5,"pmin":1,"kmax":1,"strat":"notrestpos","fill":[3,8],"cmp1":true}')
    p5.add_argument("--label", type=str, required=True)
    p5.add_argument("--sample-sub", type=Path, default=DEFAULT_SAMPLE)
    p5.add_argument("--gt-parquet", type=Path, default=DEFAULT_GT)
    p5.add_argument("--out-json", type=Path, default=None)

    p6 = sub.add_parser("tail-restore")
    p6.add_argument("--vt-work", type=Path, required=True)
    p6.add_argument("--work-dir", type=Path, required=True)
    p6.add_argument("--k", type=float, default=4.0)
    p6.add_argument("--vt-rule-json", type=str, default='{"mode":"score","c":1.0,"c1":1.5,"pmin":1,"kmax":1,"strat":"notrestpos","fill":[3,8],"cmp1":true}')
    p6.add_argument("--label", type=str, required=True)
    p6.add_argument("--sample-sub", type=Path, default=DEFAULT_SAMPLE)
    p6.add_argument("--gt-parquet", type=Path, default=DEFAULT_GT)
    p6.add_argument("--out-json", type=Path, default=None)

    p7 = sub.add_parser("overlay")
    p7.add_argument("--base-work", type=Path, required=True)
    p7.add_argument("--in-sub", type=Path, required=True)
    p7.add_argument("--work-dir", type=Path, required=True)
    p7.add_argument("--mode", type=str, default="formula_consensus")
    p7.add_argument("--scale", type=float, default=1.35)
    p7.add_argument("--label", type=str, required=True)
    p7.add_argument("--sample-sub", type=Path, default=DEFAULT_SAMPLE)
    p7.add_argument("--gt-parquet", type=Path, default=DEFAULT_GT)
    p7.add_argument("--out-json", type=Path, default=None)

    p8 = sub.add_parser("icegl")
    p8.add_argument("--base-work", type=Path, required=True)
    p8.add_argument("--in-sub", type=Path, required=True)
    p8.add_argument("--work-dir", type=Path, required=True)
    p8.add_argument("--label", type=str, required=True)
    p8.add_argument("--sample-sub", type=Path, default=DEFAULT_SAMPLE)
    p8.add_argument("--gt-parquet", type=Path, default=DEFAULT_GT)
    p8.add_argument("--out-json", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "score-vnext":
        cmd_score_vnext(args)
    elif args.cmd == "blend-post":
        cmd_blend_post(args)
    elif args.cmd == "vt0":
        run_vt0_clean(args)
    elif args.cmd == "analog-run":
        cmd_analog_run(args)
    elif args.cmd == "vt-agree":
        cmd_vt_agree(args)
    elif args.cmd == "tail-restore":
        cmd_tail_restore(args)
    elif args.cmd == "overlay":
        cmd_overlay(args)
    elif args.cmd == "icegl":
        cmd_icegl(args)


if __name__ == "__main__":
    main()
