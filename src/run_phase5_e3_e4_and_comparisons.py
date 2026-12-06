"""Phase-5 Notebook Comparisons (0.502 vs 0.522 vs 0.524) + Trials E3 & E4.

1. `--compare-notebooks`: Evaluates exact apples-to-apples performance on N=271
   zero-overlap benchmark across:
     - repo_0502_effective (v1+v80, NPX=False, VT_ENABLE=False, no Analog/Overlay/ICE+GL/STRAT)
     - milestone_0512 (after VT0)
     - milestone_0517 (after VT x Analog agreement / submission_pre_overlay.csv)
     - milestone_0521 (after Overlay + AN2 + ICE/GL / submission_pre_strat.csv)
     - xuchentao_0524 (final submission.csv with STRAT)
     - banany338_0522 (v2+x1full+v80 in VT0 + Cell 40 V18 ICEGL_KEEP1 + unkeyed _AN2_SET + STRAT)
2. `--run-e3`: Scores x1full & timstof on Stage-2 primary + outsider candidates on GPU,
   sweeps convex blends on CUSTOM, and runs full end-to-end verification if promising.
3. `--run-e4`: Tests VT0 GPU multi-scorer (x1full+v80+v1) and AGREE_TOWER=True.
"""

from __future__ import annotations

import argparse
import base64
import copy
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase5_suite import evaluate_phase5, paired_compare
from src.gpu_monitor import GPUMonitor
from src.pipeline_0524_runner import _patch_text, expand_cell_source, patch_vt_cell
from src.run_phase5_comparisons_and_experiments import (
    apply_an2_to_lists,
    apply_icegl_rerank,
    compute_overlay_dict,
    compute_weak_group,
    write_lists_csv,
)


def _prepare_scorer_bundle(src_dir: Path, dst_dir: Path, fallback_bundle: Path) -> Path:
    import torch
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("model.py", "features.py", "config.json", "config_used.json", "final_model.pt"):
        sp = src_dir / fn
        if sp.is_file():
            shutil.copy2(sp, dst_dir / fn)
        elif fn in ("model.py", "features.py", "config.json"):
            fp = fallback_bundle / fn
            if fp.is_file():
                shutil.copy2(fp, dst_dir / fn)
    if not (dst_dir / "config.json").is_file() and (dst_dir / "config_used.json").is_file():
        shutil.copy2(dst_dir / "config_used.json", dst_dir / "config.json")
    cfg_p = dst_dir / "config.json"
    if cfg_p.is_file():
        cfg_d = json.loads(cfg_p.read_text())
        if "fp_score_weight" not in cfg_d:
            cfg_d["fp_score_weight"] = 2.0
            cfg_p.write_text(json.dumps(cfg_d, indent=2) + "\n")
    ckpt_p = dst_dir / "final_model.pt"
    if ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        if isinstance(ck, dict) and "state_dict" not in ck:
            torch.save({"state_dict": ck}, ckpt_p)
    return dst_dir


def run_repo_0502_replay(work_dir: Path, nb_xu_path: Path) -> Path:
    """Reproduce repo 0.502 Kaggle-effective behavior: v1+v80, ENABLE_NPX=False, VT_ENABLE=False, stop before Analog/VT."""
    rdir = work_dir / "_replay_0502"
    rdir.mkdir(parents=True, exist_ok=True)
    out_csv = rdir / "submission_0502.csv"
    if out_csv.is_file():
        return out_csv

    shutil.copyfile(work_dir / "submission_pre_npx.csv", rdir / "submission.csv")
    shutil.copyfile(work_dir / "frozen_candidate_evidence.parquet", rdir / "frozen_candidate_evidence.parquet")
    input_view = work_dir / "_input_view"
    nb = json.loads(nb_xu_path.read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__", "display": lambda *a, **k: None, "HTML": lambda x: x, "FileLink": lambda x: x}
    for idx in (2, 3):
        src = expand_cell_source(nb["cells"][idx])
        src = _patch_text(src, input_view, rdir)
        src = src.replace("from IPython.display import display, HTML, FileLink", "# mocked")
        src += "\nIS_RERUN = True\nRUN_PIPELINE = True\nPIPELINE_DONE = True\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\nENABLE_NPX = False\n"
        exec(compile(src, f"r0502_{idx}", "exec"), ns)
    # Cell 23 (NPX) sets _NPX_ON = False; Cells 24 (NPF) and 25 (E180X) run cleanly
    for idx in (23, 24, 25):
        src = _patch_text(expand_cell_source(nb["cells"][idx]), input_view, rdir)
        exec(compile(src, f"r0502_{idx}", "exec"), ns)
    shutil.copyfile(rdir / "submission.csv", out_csv)
    print(f"[compare] Saved exact repo_0502 replay to {out_csv}", flush=True)
    return out_csv


def run_banany_0522_replay(
    work_dir: Path,
    nb_ba_path: Path,
    nb_xu_path: Path,
) -> Path:
    """Reproduce banany338 (0.522): VT0 with v2(0.125)+x1full(0.375)+v80(0.15) + Cell 40 V18 (ICEGL_KEEP1 + unkeyed _AN2_SET) + STRAT."""
    rdir = work_dir / "_replay_ba0522"
    rdir.mkdir(parents=True, exist_ok=True)
    out_csv = rdir / "submission_ba0522.csv"
    if out_csv.is_file():
        return out_csv

    input_view = work_dir / "_input_view"
    comp_dir = input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    # Copy pre-VT inputs needed by Cell 34 (VT0) + Cell 35 (Agree) + Cell 43 (STRAT)
    for fn in (
        "submission_before_vt.csv",
        "submission_pre_apex_extlib.csv",
        "submission_pre_uniq.csv",
        "frozen_candidate_evidence.parquet",
        "analog_cands.json",
        "n1c_edges.json",
    ):
        src_p = work_dir / fn
        if src_p.is_file():
            shutil.copyfile(src_p, rdir / fn)
    shutil.copyfile(work_dir / "submission_before_vt.csv", rdir / "submission.csv")
    if (work_dir / "ours_bundle").is_dir():
        shutil.copytree(work_dir / "ours_bundle", rdir / "ours_bundle", dirs_exist_ok=True)

    nb_ba = json.loads(nb_ba_path.read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__", "display": lambda *a, **k: None, "HTML": lambda x: x, "FileLink": lambda x: x}
    for idx in (2, 3):
        src = _patch_text(expand_cell_source(nb_ba["cells"][idx]), input_view, rdir)
        src = src.replace("from IPython.display import display, HTML, FileLink", "# mocked")
        src += "\nIS_RERUN = True\nRUN_PIPELINE = True\nPIPELINE_DONE = True\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\n"
        exec(compile(src, f"ba_{idx}", "exec"), ns)
    ns["OURS_BUNDLE"] = str(rdir / "ours_bundle")

    # Run Cell 34 (ba VT0 with v2+x1full+v80) + Cell 35 (Agree)
    src34 = patch_vt_cell(_patch_text(expand_cell_source(nb_ba["cells"][34]), input_view, rdir), input_view, vt_gpu=True)
    exec(compile(src34, "ba_34", "exec"), ns)
    src35 = _patch_text(expand_cell_source(nb_ba["cells"][35]), input_view, rdir)
    exec(compile(src35, "ba_35", "exec"), ns)
    shutil.copyfile(rdir / "submission.csv", rdir / "submission_pre_overlay.csv")

    # Apply Overlay + AN2
    pre_ov_df = pd.read_csv(rdir / "submission_pre_overlay.csv", dtype=str, keep_default_na=False)
    ov_fc = compute_overlay_dict(pre_ov_df, nb_xu_path, input_view, comp_dir, mode="formula_consensus", scale=1.35)
    analog_cands = json.loads((rdir / "analog_cands.json").read_text())
    # Copy analog_src for ik14 helper
    shutil.copytree(work_dir / "analog_src", rdir / "analog_src", dirs_exist_ok=True)
    an2_fc, _ = apply_an2_to_lists(ov_fc, analog_cands, rdir, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
    write_lists_csv(pre_ov_df, ov_fc, rdir / "submission_pre_an2.csv")
    write_lists_csv(pre_ov_df, an2_fc, rdir / "submission.csv")

    # Score any missing (mid, smi) pairs for ICE+GL, merging with cached ice_out & gl_out
    ice_cached = json.loads((work_dir / "ice_work" / "ice_out.json").read_text())
    gl_cached = json.loads((work_dir / "gl_work" / "gl_out.json").read_text())
    ice_hits = sorted(input_view.rglob("fuse.py"), key=lambda p: len(str(p)))
    gl_hits = sorted(input_view.rglob("gl_runner.py"), key=lambda p: len(str(p)))
    ice_pkg, gl_pkg = str(ice_hits[0].parent), str(gl_hits[0].parent)
    for p in (ice_pkg, gl_pkg):
        if p not in sys.path:
            sys.path.insert(0, p)
    import fuse as ice_fuse
    import gl_fuse
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as rdmd

    missing_cands: Dict[str, List[str]] = {}
    for mid, cands in an2_fc.items():
        top25 = cands[:25]
        fms = [rdmd.CalcMolFormula(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else "" for s in top25]
        ic = ice_fuse.ice_candidates(top25, fms, top_n=25)
        have_i = ice_cached.get(mid, {})
        have_g = gl_cached.get(mid, {})
        need = [s for s in ic if s not in have_i or s not in have_g]
        if need:
            missing_cands[mid] = ic
    if missing_cands:
        print(f"[compare ba0522] scoring {len(missing_cands)} molecules with modified top-25 isomers...", flush=True)
        test_df = pd.read_parquet(comp_dir / "test.parquet")
        items = ice_fuse.build_ice_input(test_df, missing_cands, covered_only=True)
        ice_extra = ice_fuse.run_ice(ice_pkg, items, workdir=str(rdir / "ice_extra"), device="cuda:0", budget_s=600.0, site=str(work_dir / "ice_site"))
        gl_extra = gl_fuse.run_gl(gl_pkg, items, workdir=str(rdir / "gl_extra"), device="cuda:0", budget_s=600.0, site=str(work_dir / "ice_site"), wheels=os.path.join(ice_pkg, "wheels"))
        for mid, d in (ice_extra or {}).items():
            ice_cached.setdefault(mid, {}).update(d or {})
        for mid, d in (gl_extra or {}).items():
            gl_cached.setdefault(mid, {}).update(d or {})

    # Execute banany338 Cell 40 (V18 global _AN2_SET + ICEGL_KEEP1 + AN2_LOSER_TO_END) + Cell 41 fusion logic using cached ice/gl
    src40 = _patch_text(expand_cell_source(nb_ba["cells"][40]), input_view, rdir)
    exec(compile(src40, "ba_40", "exec"), ns)

    f_cache: Dict[str, str] = {}
    new_preds = []
    for mid in pre_ov_df.molecule_id.astype(str):
        cands = an2_fc[mid]
        if len(cands) < 2:
            new_preds.append(";".join(cands))
            continue
        top25 = cands[:25]
        fms = []
        for s in top25:
            if s not in f_cache:
                m = Chem.MolFromSmiles(s)
                f_cache[s] = rdmd.CalcMolFormula(m) if m is not None else ""
            fms.append(f_cache[s])
        base_scores = [1.0 / (i + 1) for i in range(len(top25))]
        order = gl_fuse.rerank_multi(
            top25, None, base_scores, fms,
            [ice_cached.get(mid, {}), gl_cached.get(mid, {})],
            [0.5, 0.5], top_n=25, min_covered=2,
        )
        new_preds.append(";".join([top25[i] for i in order] + cands[25:]))

    res_df = pre_ov_df[["molecule_id"]].copy()
    res_df["smiles"] = new_preds
    res_df.to_csv(rdir / "submission.csv", index=False)

    # Restore original gl_fuse.rerank_multi after Cell 40 wrapper
    if hasattr(gl_fuse.rerank_multi, "_orig"):
        gl_fuse.rerank_multi = gl_fuse.rerank_multi._orig

    # Run STRAT (Cells 43 + 45 of nb_ba)
    for idx in (43, 45):
        src = _patch_text(expand_cell_source(nb_ba["cells"][idx]), input_view, rdir)
        exec(compile(src, f"ba_{idx}", "exec"), ns)
    shutil.copyfile(rdir / "submission.csv", out_csv)
    print(f"[compare] Saved banany338_0522 replay to {out_csv}", flush=True)
    return out_csv


def compare_all_notebooks(
    work_dir: Path,
    gt_parquet: Path,
    nb_xu_path: Path,
    nb_ba_path: Path,
    report_json: Path,
) -> dict:
    comp_dir = work_dir / "_input_view" / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    weak_ids = compute_weak_group(work_dir, comp_dir)
    csv_0502 = run_repo_0502_replay(work_dir, nb_xu_path)
    csv_ba0522 = run_banany_0522_replay(work_dir, nb_ba_path, nb_xu_path)

    candidates = [
        ("repo_0502_effective", csv_0502),
        ("milestone_0512_after_vt0", work_dir / "submission_before_agree.csv"),
        ("milestone_0517_pre_overlay", work_dir / "submission_pre_overlay.csv"),
        ("milestone_0521_pre_strat", work_dir / "submission_pre_strat.csv"),
        ("banany338_0522", csv_ba0522),
        ("xuchentao_0524", work_dir / "submission.csv"),
    ]
    xu_csv = work_dir / "submission.csv"
    results = {}
    for name, path in candidates:
        ev = evaluate_phase5(path, gt_parquet, weak_ids=weak_ids)
        pb = paired_compare(path, xu_csv, gt_parquet, weak_ids=weak_ids, n_boot=2000)
        results[name] = {"path": str(path), "eval": ev, "paired_vs_xuchentao_0524": pb}
        va, vn = ev["val_all"], ev["val_true_np"]
        print(
            f"  [NB {name:<25s}] val_all={va['mrr25']:.4f} (R@1={va['r1']:.3f} R@25={va['r25']:.3f})"
            f" | true_np={vn['mrr25']:.4f} | weak={ev['by_stratum']['weak']['mrr25']:.4f}"
            f" nonweak={ev['by_stratum']['nonweak']['mrr25']:.4f}",
            flush=True,
        )

    rep = json.loads(report_json.read_text()) if report_json.is_file() else {}
    rep["empirical_benchmark_n271"] = results
    report_json.write_text(json.dumps(rep, indent=2) + "\n")
    return results


def _z_norm(s: pd.Series) -> pd.Series:
    g = s.groupby(level=0)
    return (s - g.transform("mean")) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)


def run_e3_stage2_multiscorer(
    work_dir: Path,
    gt_parquet: Path,
    nb_xu_path: Path,
    out_dir: Path,
) -> dict:
    """Trial E3: Score x1full & timstof on Stage-2 primary + outsider candidates on GPU and sweep Stage-2 CUSTOM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    input_view = work_dir / "_input_view"
    code_dir = work_dir / "p2s_code"
    pub_bundle = next(p.parent for p in input_view.rglob("final_model.pt") if "casmi-spectrum-model-v1" in str(p))
    x1_src = next(p.parent for p in input_view.rglob("final_model.pt") if "casmi-scorer-x1full" in str(p))
    ts_src = next(p.parent for p in input_view.rglob("final_model.pt") if "casmi26-timstof-np-model-weights" in str(p))

    x1_bundle = _prepare_scorer_bundle(x1_src, out_dir / "x1full_bundle", pub_bundle)
    ts_bundle = _prepare_scorer_bundle(ts_src, out_dir / "timstof_bundle", pub_bundle)

    scorers = [
        ("v1", work_dir / "neural_public.parquet", work_dir / "outsider_public.parquet"),
        ("v80", work_dir / "neural_ours.parquet", work_dir / "outsider_ours.parquet"),
    ]
    for tag, bdir in [("x1full", x1_bundle), ("timstof", ts_bundle)]:
        p_out = out_dir / f"neural_{tag}.parquet"
        o_out = out_dir / f"outsider_{tag}.parquet"
        if not p_out.is_file():
            subprocess.check_call([
                sys.executable, str(code_dir / "neural_scores.py"), str(bdir), "final_model.pt",
                str(work_dir / "frozen_candidate_evidence.parquet"),
                str(work_dir / "effective_query_spectra.parquet"),
                str(p_out), "cuda",
            ])
        if not o_out.is_file() and (work_dir / "outsider_evidence.parquet").is_file():
            subprocess.check_call([
                sys.executable, str(code_dir / "neural_scores.py"), str(bdir), "final_model.pt",
                str(work_dir / "outsider_evidence.parquet"),
                str(work_dir / "effective_query_spectra.parquet"),
                str(o_out), "cuda",
            ])
        scorers.append((tag, p_out, o_out))

    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    import consensus

    def blend_parquet(pw: List[tuple], dest: Path):
        base = pd.read_parquet(pw[0][0]).set_index(["molecule_id", "smiles"])
        tot = sum(w for _, w in pw)
        sc = cs = fp = st = 0.0
        ok = base["neural_ok"].astype(bool).copy()
        for p, w in pw:
            wn = w / tot
            df = pd.read_parquet(p).set_index(["molecule_id", "smiles"]).reindex(base.index)
            sc = sc + wn * _z_norm(df["neural_score"].astype(float).fillna(0.0))
            cs = cs + wn * df["neural_cos"].astype(float).fillna(0.0)
            fp = fp + wn * df["neural_fp"].astype(float).fillna(0.0)
            st = st + wn * df["neural_std"].astype(float).fillna(0.0)
            ok = ok & df["neural_ok"].fillna(False).astype(bool)
        base["neural_score"] = sc
        base["neural_cos"] = cs
        base["neural_fp"] = fp
        base["neural_std"] = st
        base["neural_ok"] = ok
        base.reset_index().to_parquet(dest, index=False)

    smap = {name: (pp, op) for name, pp, op in scorers}
    configs = {
        "E3_base_v1_v80": [("v1", 0.5), ("v80", 0.5)],
        "E3a_v1_v80_x1full_eq": [("v1", 0.34), ("v80", 0.33), ("x1full", 0.33)],
        "E3b_v1_v80_x1full_433": [("v1", 0.40), ("v80", 0.30), ("x1full", 0.30)],
        "E3c_v1_v80_x1full_ts": [("v1", 0.25), ("v80", 0.25), ("x1full", 0.25), ("timstof", 0.25)],
    }

    res_stage2 = {}
    base_csv = work_dir / "submission_baseline0465.csv"
    ref_custom = None
    for cname, wlist in configs.items():
        cdir = out_dir / cname
        cdir.mkdir(parents=True, exist_ok=True)
        ev_p = cdir / "neural_cand.parquet"
        out_p = cdir / "outsider_cand.parquet"
        blend_parquet([(smap[n][0], w) for n, w in wlist], ev_p)
        blend_parquet([(smap[n][1], w) for n, w in wlist], out_p)
        consensus.build_variants(
            ev_p, base_csv, cdir / "variants",
            {"CUSTOM": dict(w_top=0.25, w_mid=0.75, rescue=0, label=cname)},
            3.0, out_p,
        )
        sub_c = cdir / "variants" / "submission_CUSTOM.csv"
        if ref_custom is None:
            ref_custom = sub_c
        ev = evaluate_phase5(sub_c, gt_parquet)
        pb = paired_compare(sub_c, ref_custom, gt_parquet, n_boot=2000)
        res_stage2[cname] = {"eval": ev, "paired_vs_base_custom": pb}
        print(
            f"  [{cname:<24s}] CUSTOM val_all={ev['val_all']['mrr25']:.4f} ({pb['val_all']['delta']:+.4f}, p={pb['val_all']['p_le_0']:.3f})"
            f" | true_np={ev['val_true_np']['mrr25']:.4f} ({pb['val_true_np']['delta']:+.4f})",
            flush=True,
        )

    (out_dir / "e3_stage2_sweep.json").write_text(json.dumps(res_stage2, indent=2) + "\n")
    return res_stage2


def run_e4_vt_and_agree(
    work_dir: Path,
    gt_parquet: Path,
    nb_xu_path: Path,
    out_dir: Path,
) -> dict:
    """Trial E4: Test VT0 GPU multi-scorer (x1full+v80+v1) and AGREE_TOWER=True."""
    out_dir.mkdir(parents=True, exist_ok=True)
    input_view = work_dir / "_input_view"
    comp_dir = input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    weak_ids = compute_weak_group(work_dir, comp_dir)
    xu_csv = work_dir / "submission.csv"
    sample_df = pd.read_csv(xu_csv, dtype=str, keep_default_na=False)
    nb_xu = json.loads(nb_xu_path.read_text(encoding="utf-8"))

    # E4a: AGREE_TOWER=True on existing vt_lists.json (instant <2s!)
    rdir_t = out_dir / "e4a_agree_tower"
    rdir_t.mkdir(parents=True, exist_ok=True)
    for fn in ("vt_lists.json", "analog_cands.json", "submission_before_vt.csv"):
        shutil.copyfile(work_dir / fn, rdir_t / fn)
    shutil.copytree(work_dir / "vt_channel", rdir_t / "vt_channel", dirs_exist_ok=True)
    shutil.copyfile(work_dir / "submission_before_agree.csv", rdir_t / "submission.csv")
    ns_t: dict = {"__name__": "__main__", "display": lambda *a, **k: None, "HTML": lambda x: x, "FileLink": lambda x: x}
    for idx in (2, 3):
        s = _patch_text(expand_cell_source(nb_xu["cells"][idx]), input_view, rdir_t)
        s = s.replace("from IPython.display import display, HTML, FileLink", "# mocked")
        s += "\nIS_RERUN = True\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\n"
        exec(compile(s, f"e4a_{idx}", "exec"), ns_t)
    ns_t["VT_RULE"] = {
        "mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1,
        "strat": "notrestpos", "fill": [3, 8], "cmp1": True,
    }
    s35 = _patch_text(expand_cell_source(nb_xu["cells"][35]), input_view, rdir_t)
    s35 = s35.replace("AGREE_TOWER = False", "AGREE_TOWER = True")
    exec(compile(s35, "e4a_35", "exec"), ns_t)

    # Replay Overlay + AN2 + ICE/GL (reusing cached ice/gl!) + STRAT on e4a pre_overlay
    shutil.copyfile(rdir_t / "submission.csv", rdir_t / "submission_pre_overlay.csv")
    pre_df_t = pd.read_csv(rdir_t / "submission_pre_overlay.csv", dtype=str, keep_default_na=False)
    pre_lists_t = {str(m): [t for t in s.split(";") if t] for m, s in zip(pre_df_t.molecule_id, pre_df_t.smiles)}
    ov_fc_t = compute_overlay_dict(pre_df_t, nb_xu_path, input_view, comp_dir, mode="formula_consensus", scale=1.35)
    analog_cands = json.loads((work_dir / "analog_cands.json").read_text())
    an2_t, _ = apply_an2_to_lists(ov_fc_t, analog_cands, work_dir, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
    ice_out = json.loads((work_dir / "ice_work" / "ice_out.json").read_text())
    gl_out = json.loads((work_dir / "gl_work" / "gl_out.json").read_text())
    icegl_t = apply_icegl_rerank(an2_t, input_view, [ice_out, gl_out], [0.5, 0.5])
    final_t = {m: (pre_lists_t[m] if m in weak_ids else icegl_t[m]) for m in pre_lists_t}
    p_e4a = write_lists_csv(sample_df, final_t, rdir_t / "submission_final_e4a.csv")

    # E4b: VT0 with 3 scorers (x1full:0.45, v80:0.20, v1:0.15) on CUDA
    rdir_v = out_dir / "e4b_vt_3scorers"
    p_e4b = rdir_v / "submission_final_e4b.csv"
    if not p_e4b.is_file():
        rdir_v.mkdir(parents=True, exist_ok=True)
        for fn in ("submission_before_vt.csv", "submission_pre_apex_extlib.csv", "submission_pre_uniq.csv",
                   "frozen_candidate_evidence.parquet", "analog_cands.json", "n1c_edges.json"):
            if (work_dir / fn).is_file():
                shutil.copyfile(work_dir / fn, rdir_v / fn)
        shutil.copyfile(work_dir / "submission_before_vt.csv", rdir_v / "submission.csv")
        if (work_dir / "ours_bundle").is_dir():
            shutil.copytree(work_dir / "ours_bundle", rdir_v / "ours_bundle", dirs_exist_ok=True)
        ns_v: dict = {"__name__": "__main__", "display": lambda *a, **k: None, "HTML": lambda x: x, "FileLink": lambda x: x}
        for idx in (2, 3):
            s = _patch_text(expand_cell_source(nb_xu["cells"][idx]), input_view, rdir_v)
            s = s.replace("from IPython.display import display, HTML, FileLink", "# mocked")
            s += "\nIS_RERUN = True\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\n"
            exec(compile(s, f"e4b_{idx}", "exec"), ns_v)
        ns_v["OURS_BUNDLE"] = str(rdir_v / "ours_bundle")
        s34 = patch_vt_cell(_patch_text(expand_cell_source(nb_xu["cells"][34]), input_view, rdir_v), input_view, vt_gpu=True)
        s34 = s34.replace(
            "['casmi-scorer-x1full/**/final_model.pt', 0.5], [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15]",
            "['casmi-scorer-x1full/**/final_model.pt', 0.45], [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.20], ['casmi-spectrum-model-v1/**/final_model.pt', 0.15]",
        )
        exec(compile(s34, "e4b_34", "exec"), ns_v)
        s35_b = _patch_text(expand_cell_source(nb_xu["cells"][35]), input_view, rdir_v)
        ns_v["VT_RULE"] = dict(ns_t["VT_RULE"])
        exec(compile(s35_b, "e4b_35", "exec"), ns_v)
        shutil.copyfile(rdir_v / "submission.csv", rdir_v / "submission_pre_overlay.csv")
        pre_df_v = pd.read_csv(rdir_v / "submission_pre_overlay.csv", dtype=str, keep_default_na=False)
        pre_lists_v = {str(m): [t for t in s.split(";") if t] for m, s in zip(pre_df_v.molecule_id, pre_df_v.smiles)}
        ov_fc_v = compute_overlay_dict(pre_df_v, nb_xu_path, input_view, comp_dir, mode="formula_consensus", scale=1.35)
        an2_v, _ = apply_an2_to_lists(ov_fc_v, analog_cands, work_dir, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
        icegl_v = apply_icegl_rerank(an2_v, input_view, [ice_out, gl_out], [0.5, 0.5])
        final_v = {m: (pre_lists_v[m] if m in weak_ids else icegl_v[m]) for m in pre_lists_v}
        p_e4b = write_lists_csv(sample_df, final_v, p_e4b)

    results = {}
    for tag, csv_p in [("E4a_agree_tower", p_e4a), ("E4b_vt_3scorers", p_e4b)]:
        ev = evaluate_phase5(csv_p, gt_parquet, weak_ids=weak_ids)
        pb = paired_compare(csv_p, xu_csv, gt_parquet, weak_ids=weak_ids, n_boot=2000)
        results[tag] = {"eval": ev, "paired_vs_xu0524": pb}
        print(
            f"  [{tag:<24s}] val_all={ev['val_all']['mrr25']:.4f} ({pb['val_all']['delta']:+.4f}, p={pb['val_all']['p_le_0']:.3f})"
            f" | true_np={ev['val_true_np']['mrr25']:.4f} ({pb['val_true_np']['delta']:+.4f})",
            flush=True,
        )
    (out_dir / "e4_trials.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--gt-parquet", type=Path, required=True)
    ap.add_argument("--nb-xu", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_xu_0524.ipynb")
    ap.add_argument("--nb-ba", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_ba_0522.ipynb")
    ap.add_argument("--compare-notebooks", action="store_true")
    ap.add_argument("--run-e3", action="store_true")
    ap.add_argument("--run-e4", action="store_true")
    ap.add_argument("--gpu-log", type=Path, default=None)
    args = ap.parse_args()

    wd = args.work_dir.resolve()
    gt = args.gt_parquet.resolve()
    if args.compare_notebooks:
        compare_all_notebooks(wd, gt, args.nb_xu.resolve(), args.nb_ba.resolve(), REPO_ROOT / "results" / "notebook_verification_report.json")
    if args.run_e3:
        if args.gpu_log:
            with GPUMonitor(args.gpu_log, interval_sec=2):
                run_e3_stage2_multiscorer(wd, gt, args.nb_xu.resolve(), wd / "e3_multiscorer")
        else:
            run_e3_stage2_multiscorer(wd, gt, args.nb_xu.resolve(), wd / "e3_multiscorer")
    if args.run_e4:
        if args.gpu_log:
            with GPUMonitor(args.gpu_log, interval_sec=2):
                run_e4_vt_and_agree(wd, gt, args.nb_xu.resolve(), wd / "e4_vt_agree")
        else:
            run_e4_vt_and_agree(wd, gt, args.nb_xu.resolve(), wd / "e4_vt_agree")


if __name__ == "__main__":
    main()
