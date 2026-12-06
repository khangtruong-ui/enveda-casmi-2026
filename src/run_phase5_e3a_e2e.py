"""End-to-end validation of Stage-2 E3a (v1 + v80 + x1full) propagated through post-layers, VT0+Agree, and CombE/CombF."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase5_suite import evaluate_phase5, paired_compare
from src.gpu_monitor import GPUMonitor
from src.pipeline_0524_runner import _patch_text, expand_cell_source, patch_vt_cell
from src.run_phase5_comparisons_and_experiments import (
    apply_an2_to_lists,
    apply_icegl_rerank,
    compute_frag_scores_for_work,
    compute_overlay_dict,
    compute_weak_group,
    write_lists_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-work-dir", type=Path, default=REPO_ROOT / "work" / "full271_0524")
    ap.add_argument("--e2e-work-dir", type=Path, default=REPO_ROOT / "work" / "full271_e3a_e2e")
    ap.add_argument("--gt-parquet", type=Path, default=REPO_ROOT / "work" / "phase5_bench" / "ext_unseen_ground_truth.parquet")
    ap.add_argument("--nb-xu", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_xu_0524.ipynb")
    ap.add_argument("--gpu-log", type=Path, default=REPO_ROOT / "work" / "logs" / "gpu_full271_e3a_e2e.csv")
    ap.add_argument("--resume-from-p5tail", action="store_true")
    args = ap.parse_args()

    base = args.base_work_dir.resolve()
    wd = args.e2e_work_dir.resolve()
    gt = args.gt_parquet.resolve()
    nb_xu_path = args.nb_xu.resolve()

    if not args.resume_from_p5tail:
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True, exist_ok=True)

        # 1. Symlink / copy upstream frozen Stage-1 & Analog assets (no test leakage!)
        for dname in ("_input_view", "eng", "ours_bundle", "analog_src", "ice_site", "numba_cache", "v43_v4code"):
            src_p = base / dname
            if src_p.exists():
                os.symlink(src_p, wd / dname)
        for fname in (
            "eng_lists.json",
            "pc_lists.json",
            "e004_candidate_inputs.json",
            "effective_query_spectra.parquet",
            "frozen_candidate_evidence.parquet",
            "outsider_evidence.parquet",
            "submission_baseline0465.csv",
            "frozen_run_info.json",
            "execution_receipt.json",
            "analog_logits.npz",
            "analog_cands.json",
            "analog_audit.csv",
            "frag_rescore.py",
        ):
            src_p = base / fname
            if src_p.is_file():
                shutil.copyfile(src_p, wd / fname)
        # p2s_code holds frozen_0465.ipynb patched for base -> copy & patch paths to wd
        shutil.copytree(base / "p2s_code", wd / "p2s_code", dirs_exist_ok=True)

        # Plug in E3a (1/3 v1 + 1/3 v80 + 1/3 x1full) neural features
        e3a_dir = base / "e3_multiscorer" / "E3a_v1_v80_x1full_eq"
        shutil.copyfile(e3a_dir / "neural_cand.parquet", wd / "neural_candidate_features.parquet")
        shutil.copyfile(e3a_dir / "outsider_cand.parquet", wd / "outsider_neural_features.parquet")

    input_view = wd / "_input_view"
    comp_dir = input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    nb = json.loads(nb_xu_path.read_text(encoding="utf-8"))
    cells = nb["cells"]

    ns: dict = {
        "__name__": "__main__",
        "display": lambda *a, **k: None,
        "HTML": lambda x: x,
        "FileLink": lambda x: x,
    }
    t0 = time.time()
    with GPUMonitor(args.gpu_log, interval_sec=2):
        # Execute config / setup cells (2, 3, 8, 9) without overwriting p2s_code
        for idx in (2, 3):
            s = _patch_text(expand_cell_source(cells[idx]), input_view, wd)
            s = s.replace("from IPython.display import display, HTML, FileLink", "# mocked")
            s += "\nQUIET_LOGS = True\nIS_RERUN = True\nRUN_PIPELINE = True\nSHOW = False\ntiles = lambda *a, **k: None\ntable_html = lambda *a, **k: None\n"
            exec(compile(s, f"e3a_cell_{idx}", "exec"), ns)

        # Load Cell 7 sha/pins & Cell 8 helpers + Cell 9 UI stubs
        exec(compile(expand_cell_source(cells[7]), "e3a_cell_7", "exec"), ns)
        s8 = _patch_text(expand_cell_source(cells[8]), input_view, wd)
        exec(compile(s8, "e3a_cell_8", "exec"), ns)
        s9 = _patch_text(expand_cell_source(cells[9]), input_view, wd)
        exec(compile(s9, "e3a_cell_9", "exec"), ns)

        ns["FROZEN"] = wd / "p2s_code" / "frozen_0465.ipynb"
        import hashlib as _hl
        ns["FROZEN_SHA256"] = _hl.sha256(ns["FROZEN"].read_bytes()).hexdigest()
        if str(ns["CODE"]) not in sys.path:
            sys.path.insert(0, str(ns["CODE"]))
        from bundle import find_bundle
        ns["PUB_BUNDLE"] = find_bundle(str(input_view), wd, ns["MODEL_PINS"])
        ns["OURS_BUNDLE"] = str(wd / "ours_bundle")
        ns["BUNDLE"] = ns["OURS_BUNDLE"]
        ns["PIPELINE_DONE"] = True
        ns["NEURAL_OK"] = True
        ns["OUTSIDERS_OK"] = True

        if args.resume_from_p5tail:
            shutil.copyfile(wd / "submission_pre_p5tail.csv", wd / "submission.csv")
            cell_list = [19, 20, 21, 22, 23, 24, 25, 34, 35]
        else:
            # Stage 3 consensus using E3a neural features
            ok, report, moves = ns["build_consensus"]()
            assert ok, "build_consensus failed"
            ns["CONSENSUS_OK"], ns["REPORT"], ns["MOVES"] = ok, report, moves
            sub_name = ns["choose_and_submit"]()
            ns["SUBMITTED"] = sub_name
            shutil.copy2(ns["VARIANTS_DIR"] / "submission_V2.csv", wd / "submission_control_V2.csv")
            cell_list = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 34, 35]

        # Post_layers -> Cell 34 (VT0 GPU) -> Cell 35 (Agree)
        for idx in cell_list:
            s = expand_cell_source(cells[idx])
            s = _patch_text(s, input_view, wd)
            if idx == 19:
                s = s.replace("if rdkit.__version__ != _P5_RDKIT:", "if rdkit.__version__ < '2026.03':")
                # Reuse identical frozen Stage-1 Engine-1 P5 output from base/p5tail_e1.json
                s = s.replace(
                    "e1 = _p5_rerun(deadline - merge_guard, root)",
                    f"import json as _r_json\n            e1 = _r_json.loads(open({str(base / 'p5tail_e1.json')!r}).read())\n            open(root / 'p5tail_e1.json', 'w').write(_r_json.dumps(e1))",
                )
            elif idx == 34:
                s = patch_vt_cell(s, input_view, vt_gpu=True)
            print(f"[e3a_e2e] Running Cell {idx}...", flush=True)
            exec(compile(s, f"e3a_cell_{idx}", "exec"), ns)

        shutil.copyfile(wd / "submission.csv", wd / "submission_pre_overlay.csv")
        pre_ov_df = pd.read_csv(wd / "submission_pre_overlay.csv", dtype=str, keep_default_na=False)
        pre_ov_lists = {str(m): [t for t in s.split(";") if t] for m, s in zip(pre_ov_df.molecule_id, pre_ov_df.smiles)}
        weak_ids = compute_weak_group(wd, comp_dir)
        analog_cands = json.loads((wd / "analog_cands.json").read_text())

        ov_cc = compute_overlay_dict(pre_ov_df, nb_xu_path, input_view, comp_dir, mode="corroborated_challenger", scale=1.35)
        ov_sa = compute_overlay_dict(pre_ov_df, nb_xu_path, input_view, comp_dir, mode="source_agreement", scale=1.35)
        an2_cc, _ = apply_an2_to_lists(ov_cc, analog_cands, wd, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
        an2_sa, _ = apply_an2_to_lists(ov_sa, analog_cands, wd, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)

        # Merge cached ICE/GL (plus any prior ice_extra/gl_extra) and compute any newly exposed top-25 isomers
        ice_out = json.loads((base / "ice_work" / "ice_out.json").read_text())
        gl_out = json.loads((base / "gl_work" / "gl_out.json").read_text())
        for ex_dir, target in ((wd / "ice_extra" / "ice_out.json", ice_out), (wd / "gl_extra" / "gl_out.json", gl_out)):
            if ex_dir.is_file():
                for mid, d in (json.loads(ex_dir.read_text()) or {}).items():
                    if isinstance(d, dict):
                        target.setdefault(mid, {}).update(d)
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
        for dsrc in (pre_ov_lists, an2_cc, an2_sa):
            for mid, cands in dsrc.items():
                top25 = cands[:25]
                if len(top25) < 2:
                    continue
                fms = [rdmd.CalcMolFormula(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else "" for s in top25]
                ic = ice_fuse.ice_candidates(top25, fms, top_n=25)
                if not ic:
                    continue
                have_i = ice_out.get(mid, {})
                have_g = gl_out.get(mid, {})
                need = [s for s in ic if s not in have_i or s not in have_g]
                if need:
                    cur = set(missing_cands.get(mid, []))
                    cur.update(ic)
                    missing_cands[mid] = list(cur)

        if missing_cands:
            print(f"[e3a_e2e] Scoring {len(missing_cands)} molecules with new top-25 isomers in ICE+GL...", flush=True)
            test_df = pd.read_parquet(comp_dir / "test.parquet")
            items = ice_fuse.build_ice_input(test_df, missing_cands, covered_only=True)
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            ice_wd = str(wd / ("ice_extra_p5" if args.resume_from_p5tail else "ice_extra"))
            gl_wd = str(wd / ("gl_extra_p5" if args.resume_from_p5tail else "gl_extra"))
            ice_ex = ice_fuse.run_ice(ice_pkg, items, workdir=ice_wd, device=dev, budget_s=600.0, site=str(base / "ice_site"))
            gl_ex = gl_fuse.run_gl(gl_pkg, items, workdir=gl_wd, device=dev, budget_s=600.0, site=str(base / "ice_site"), wheels=os.path.join(ice_pkg, "wheels"))
            for mid, d in (ice_ex or {}).items():
                if isinstance(d, dict):
                    ice_out.setdefault(mid, {}).update(d)
            for mid, d in (gl_ex or {}).items():
                if isinstance(d, dict):
                    gl_out.setdefault(mid, {}).update(d)

        (wd / "ice_out_merged.json").write_text(json.dumps(ice_out))
        (wd / "gl_out_merged.json").write_text(json.dumps(gl_out))

        # Compute frag_rescore cache for E3a pre_ov + an2_cc/an2_sa
        frag_cache_p = wd / "frag_scores.json"
        if args.resume_from_p5tail and frag_cache_p.is_file():
            frag_cache_p.unlink()
        frag_in = {m: list(dict.fromkeys(pre_ov_lists[m][:25] + an2_cc[m][:25] + an2_sa[m][:25])) for m in pre_ov_lists}
        frag_sc = compute_frag_scores_for_work(wd, comp_dir, frag_in, frag_cache_p)
        frag_uncov = {
            mid: sc
            for mid, sc in frag_sc.items()
            if sum(v is not None for v in (gl_out.get(mid) or {}).values()) < 2
        }

        wk_d = apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], keep1_mids=weak_ids)
        nw_cc = apply_icegl_rerank(an2_cc, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25])
        nw_sa = apply_icegl_rerank(an2_sa, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25])
        variants = {
            "P5_E3a_CombE_corrob": {m: (wk_d[m] if m in weak_ids else nw_cc[m]) for m in pre_ov_lists},
            "P5_E3a_CombF_srcagree": {m: (wk_d[m] if m in weak_ids else nw_sa[m]) for m in pre_ov_lists},
        }

    xu_csv = base / "submission.csv"
    comb_f_csv = base / "final_stack" / "P5_CombF_weakKeep1_nonweakSrcAgree_icegl_fragUncov025.csv"
    comb_e_csv = base / "final_stack" / "P5_CombE_weakKeep1_nonweakCorrob_icegl_fragUncov025.csv"
    sample_df = pd.read_csv(xu_csv, dtype=str, keep_default_na=False)
    out = {}
    for name, lst_d in variants.items():
        p = write_lists_csv(sample_df, lst_d, wd / f"{name}.csv")
        ev = evaluate_phase5(p, gt, weak_ids=weak_ids)
        pb_xu = paired_compare(p, xu_csv, gt, weak_ids=weak_ids, n_boot=2000)
        pb_f = paired_compare(p, comb_f_csv, gt, weak_ids=weak_ids, n_boot=2000)
        pb_e = paired_compare(p, comb_e_csv, gt, weak_ids=weak_ids, n_boot=2000)
        out[name] = {
            "csv": str(p),
            "elapsed_s": round(time.time() - t0, 1),
            "eval": ev,
            "paired_vs_xuchentao_0524": pb_xu,
            "paired_vs_P5_CombF": pb_f,
            "paired_vs_P5_CombE": pb_e,
        }
        va, vn = ev["val_all"], ev["val_true_np"]
        print(
            f"  [{name:<24s}] val_all={va['mrr25']:.4f} (vs_xu={pb_xu['val_all']['delta']:+.4f}, vs_F={pb_f['val_all']['delta']:+.4f})"
            f" | true_np={vn['mrr25']:.4f} (vs_xu={pb_xu['val_true_np']['delta']:+.4f}, vs_F={pb_f['val_true_np']['delta']:+.4f})",
            flush=True,
        )

    (wd / "e3a_e2e_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
