"""Phase-5 Notebook Comparisons & Fast Late-Stage Experiments (E1 & E2).

Reuses cached artifacts (`submission_pre_overlay.csv`, `analog_cands.json`,
`ice_work/ice_out.json`, `gl_work/gl_out.json`, `frozen_candidate_evidence.parquet`,
`submission_pre_apex_extlib.csv`, `submission_pre_uniq.csv`, `submission_before_vt.csv`)
to evaluate apples-to-apples comparisons across 0.502 / 0.522 / 0.524 and run
hypothesis-driven Trials E1 (Smart-STRAT & late gating) and E2 (GLACIER N1/H1N1
proxy + physical frag_rescore isomer tie-breaker).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase5_suite import evaluate_phase5, paired_compare
from src.gpu_monitor import GPUMonitor
from src.pipeline_0524_runner import expand_cell_source


def compute_weak_group(work_dir: Path, comp_dir: Path, lib_tau: float = 0.825) -> Set[str]:
    ev = work_dir / "frozen_candidate_evidence.parquet"
    pre = work_dir / "submission_pre_apex_extlib.csv"
    pu = work_dir / "submission_pre_uniq.csv"
    bv = work_dir / "submission_before_vt.csv"
    sub = pd.read_csv(work_dir / "submission.csv", dtype=str, keep_default_na=False)
    test = pd.read_parquet(comp_dir / "test.parquet", columns=["molecule_id", "ionization_mode"])
    lm = pd.read_parquet(ev, columns=["molecule_id", "library_max"]).groupby("molecule_id").library_max.max().to_dict()

    def rd(p: Path) -> Dict[str, str]:
        if not p.is_file():
            return {}
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        return dict(zip(df.iloc[:, 0], df.iloc[:, 1]))

    pr, cur, ref = rd(pre), rd(pu), rd(bv)
    po = test.assign(p=test.ionization_mode.astype(str).str.lower().str.startswith("pos")).groupby("molecule_id").p.all().to_dict()
    r1 = lambda s: s.split(";")[0]
    weak: Set[str] = set()
    for m, x in zip(sub.molecule_id, sub.smiles):
        m = str(m)
        x0 = ref.get(m, x)
        if not lm.get(m, 0.0) >= lib_tau and r1(pr.get(m, x0)) == r1(cur.get(m, x0)) and bool(po.get(m, False)):
            weak.add(m)
    return weak


def load_overlay_module(nb_path: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src38 = expand_cell_source(nb["cells"][38])
    cut = src38.index("import time as _ov_time")
    ns: dict = {}
    exec(compile(src38[:cut], "overlay_mod", "exec"), ns)
    return ns


def compute_overlay_dict(
    pre_df: pd.DataFrame,
    nb_path: Path,
    input_view: Path,
    comp_dir: Path,
    mode: str = "formula_consensus",
    scale: float = 1.35,
) -> Dict[str, List[str]]:
    ov = load_overlay_module(nb_path)
    import importlib.util

    pool, = input_view.rglob("casmi26-v2-pool/pool_meta.parquet")
    annotation, = [
        p
        for p in input_view.rglob("pubchemlite_annotations.parquet")
        if "casmi26-pubchem-popularity-prior" in str(p) and (p.parent / "pool_lsid.npy").is_file()
    ]
    chem_file, = input_view.rglob("casmi26-v4b-models/code/casmi/chem.py")
    spec = importlib.util.spec_from_file_location("casmi_mass_conversion_ov", str(chem_file))
    mass_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mass_module)

    spectra = pd.read_parquet(comp_dir / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz"])
    spectra["neutral"] = mass_module.neutral_mass(spectra.precursor_mz, spectra.adduct)
    masses = spectra.groupby("molecule_id").neutral.median().dropna().to_dict()

    @lru_cache(maxsize=None)
    def identify(smiles: str):
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return "", ""
        key = mass_module.score_key(smiles) or Chem.MolToInchiKey(mol)[:14]
        return key, rdmd.CalcMolFormula(mol)

    lists = {str(m): [t for t in s.split(";") if t] for m, s in zip(pre_df.molecule_id, pre_df.smiles)}
    keys = {identify(s)[0] for lst in lists.values() for s in lst[:25]} - {""}
    priors = ov["catalogue"](pool, annotation, keys)

    out: Dict[str, List[str]] = {}
    for mid, lst in lists.items():
        if len(lst) < 2:
            out[mid] = list(lst)
            continue
        rows = []
        for smiles in lst[:25]:
            key, formula = identify(smiles)
            rows.append((formula, *priors.get(key, (0, 0, 0, 0, 0))))
        order = ov["evidence_order"](rows, masses.get(mid), mode, scale)
        out[mid] = [lst[j] for j in order] + lst[25:]
    return out


def apply_an2_to_lists(
    lists: Dict[str, List[str]],
    analog_cands: dict,
    work_dir: Path,
    direct_tau: float = 0.80,
    min_pred: float = -0.5,
    top_share: float = 0.5,
    slot: int = 2,
    only_mids: Optional[Set[str]] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Apply AN2 analog insertion and return (new_lists, per_mid_inserted_smiles)."""
    src = str(work_dir / "analog_src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import analog_core as ac

    elig = []
    for mid in lists:
        if only_mids is not None and mid not in only_mids:
            continue
        a = analog_cands.get(mid)
        if not a or float(a.get("direct", 1.0)) >= direct_tau or not a.get("cands"):
            continue
        k, pr = max(a["cands"].items(), key=lambda kv: kv[1])
        s = (a.get("smiles") or {}).get(k)
        if s is None:
            continue
        if float(pr) >= min_pred:
            elig.append((float(pr), mid, k, s))
    elig.sort(reverse=True)
    chosen = {m: (k, s, pr) for pr, m, k, s in elig[: int(round(top_share * len(elig)))]}

    out_lists: Dict[str, List[str]] = {}
    inserted_map: Dict[str, str] = {}
    for mid, lst in lists.items():
        c = chosen.get(mid)
        if c is None:
            out_lists[mid] = list(lst)
            continue
        k, s, _ = c
        cur = list(lst[:25])
        keys = [ac.ik14(t) for t in cur]
        if k in keys[:slot]:
            out_lists[mid] = list(lst)
            continue
        if k in keys:
            j = keys.index(k)
            s = cur.pop(j)
            keys.pop(j)
        new_l = cur[: slot - 1] + [s] + cur[slot - 1 :]
        new_l = new_l[:25]
        out_lists[mid] = new_l
        if len(new_l) >= slot and (len(lst) < slot or new_l[slot - 1] != lst[slot - 1]):
            inserted_map[mid] = new_l[slot - 1]
    return out_lists, inserted_map


def _formula_of(s: str, cache: Dict[str, str]) -> str:
    if s not in cache:
        m = Chem.MolFromSmiles(s)
        cache[s] = rdmd.CalcMolFormula(m) if m is not None else ""
    return cache[s]


def apply_icegl_rerank(
    lists: Dict[str, List[str]],
    input_view: Path,
    score_dicts_by_mid: List[Dict[str, Dict[str, float]]],
    lams: List[float],
    keep1_mids: Optional[Set[str]] = None,
    an2_challenger_map: Optional[Dict[str, str]] = None,
    an2_loser_pos: Optional[int] = None,
) -> Dict[str, List[str]]:
    gl_hits = sorted(input_view.rglob("gl_fuse.py"), key=lambda p: len(str(p)))
    gl_pkg = str(gl_hits[0].parent)
    if gl_pkg not in sys.path:
        sys.path.insert(0, gl_pkg)
    import gl_fuse

    f_cache: Dict[str, str] = {}
    out: Dict[str, List[str]] = {}
    for mid, cands in lists.items():
        if len(cands) < 2:
            out[mid] = list(cands)
            continue
        top25 = list(cands[:25])
        fms = [_formula_of(s, f_cache) for s in top25]
        base_scores = [1.0 / (i + 1) for i in range(len(top25))]
        s_dicts = [sd.get(mid, {}) for sd in score_dicts_by_mid]

        keep1 = keep1_mids is not None and mid in keep1_mids
        if not keep1:
            order = gl_fuse.rerank_multi(top25, None, base_scores, fms, s_dicts, lams, top_n=25, min_covered=2)
        else:
            # Optional keyed AN2 challenger exception (fixes banany338's unkeyed _AN2_SET bug!)
            an2_smi = an2_challenger_map.get(mid) if an2_challenger_map else None
            if an2_smi and len(top25) > 2 and top25[1] == an2_smi:
                free = gl_fuse.rerank_multi(top25, None, base_scores, fms, s_dicts, lams, top_n=25, min_covered=2)
                if free and free[0] == 1:
                    order = free
                else:
                    rest = [0] + list(range(2, len(top25)))
                    sub_sd = [
                        {top25[i]: d.get(top25[i]) for i in rest if top25[i] in d}
                        for d in s_dicts
                    ]
                    sub_ord = gl_fuse.rerank_multi(
                        [top25[i] for i in rest],
                        None,
                        [base_scores[i] for i in range(len(rest))],
                        [fms[i] for i in rest],
                        sub_sd,
                        lams,
                        top_n=len(rest),
                        min_covered=2,
                    )
                    reranked_rest = [rest[i] for i in sub_ord]
                    if an2_loser_pos is not None:
                        pos = min(max(1, an2_loser_pos - 1), len(reranked_rest))
                        reranked_rest.insert(pos, 1)
                        order = reranked_rest
                    else:
                        order = reranked_rest + [1]
            else:
                rest = list(range(1, len(top25)))
                sub_sd = [
                    {top25[i]: d.get(top25[i]) for i in rest if top25[i] in d}
                    for d in s_dicts
                ]
                sub_ord = gl_fuse.rerank_multi(
                    [top25[i] for i in rest],
                    None,
                    [base_scores[i] for i in range(1, len(top25))],
                    [fms[i] for i in rest],
                    sub_sd,
                    lams,
                    top_n=len(rest),
                    min_covered=2,
                )
                order = [0] + [rest[i] for i in sub_ord]
        out[mid] = [top25[i] for i in order] + cands[25:]
    return out


def compute_frag_scores_for_work(
    work_dir: Path,
    comp_dir: Path,
    lists: Dict[str, List[str]],
    out_json: Path,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Compute Numba frag_rescore (<=2-bond cleavage MS/MS explained intensity) for same-formula top-25 groups."""
    if out_json.is_file():
        return json.loads(out_json.read_text())

    t0 = time.time()
    frag_dir = str(work_dir)
    if frag_dir not in sys.path:
        sys.path.insert(0, frag_dir)
    import frag_rescore as frag
    frag.warmup()

    test_df = pd.read_parquet(comp_dir / "test.parquet")
    by_mid = {str(m): g for m, g in test_df.groupby("molecule_id", sort=False)}
    f_cache: Dict[str, str] = {}
    mol_cache: dict = {}

    def select_spectra(frame, max_n=12):
        out_sp = []
        by_b = {}
        for r in frame.itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, dtype=float).ravel()
            it = np.asarray(r.ms2_normalized_intensities, dtype=float).ravel()
            n = min(len(mz), len(it))
            mz, it = mz[:n], it[:n]
            good = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            if good.sum() < 4:
                continue
            order = np.argsort(it[good])[-120:]
            mz, it = mz[good][order], it[good][order]
            ce = getattr(r, "collision_energy_ev", 30)
            try:
                e = float(np.nanmean(np.atleast_1d(np.asarray(ce, float)))) if ce is not None else 30.0
                if not np.isfinite(e):
                    e = 30.0
            except Exception:
                e = 30.0
            adduct = str(getattr(r, "adduct", "[M+H]+"))
            ion = str(getattr(r, "ionization_mode", "positive")).lower()
            mode = 1 if ion.startswith("pos") else -1
            item = {"mz": mz, "it": it, "adduct": adduct, "prec": float(r.precursor_mz), "mode": mode}
            by_b.setdefault((adduct, round(e / 10)), []).append((int(good.sum()), item))
        for k in sorted(by_b):
            out_sp += [v for _, v in sorted(by_b[k], key=lambda x: -x[0])[:2]]
        return out_sp[:max_n]

    res: Dict[str, Dict[str, Optional[float]]] = {}
    for mid, cands in lists.items():
        top25 = cands[:25]
        fms = [_formula_of(s, f_cache) for s in top25]
        cnt: Dict[str, int] = {}
        for fm in fms:
            if fm:
                cnt[fm] = cnt.get(fm, 0) + 1
        iso_cands = [s for s, fm in zip(top25, fms) if fm and cnt[fm] >= 2]
        if not iso_cands or mid not in by_mid:
            continue
        sp = select_spectra(by_mid[mid])
        if not sp:
            continue
        scs = frag.score_molecule(sp, iso_cands, cache=mol_cache)
        res[mid] = {s: (None if v is None or not np.isfinite(v) else float(v)) for s, v in zip(iso_cands, scs)}
        if len(mol_cache) > 35000:
            mol_cache.clear()

    out_json.write_text(json.dumps(res))
    print(f"[frag_scores] computed for {len(res)} multi-isomer molecules in {time.time() - t0:.1f}s", flush=True)
    return res


def run_gl_policy(
    work_dir: Path,
    input_view: Path,
    comp_dir: Path,
    nb_path: Path,
    lists: Dict[str, List[str]],
    policy: str,
    out_json: Path,
) -> Dict[str, Dict[str, Optional[float]]]:
    if out_json.is_file():
        return json.loads(out_json.read_text())

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src40 = expand_cell_source(nb["cells"][40])
    # Extract _fw_keep_below, _fw_proxy, _fw_gl_items from Cell 40
    cut_s = src40.index("_FW_PROTON")
    cut_e = src40.index("def _fw_selftest")
    ns: dict = {"math": __import__("math")}
    exec(compile(src40[cut_s:cut_e], "fw_proxy", "exec"), ns)

    ice_hits = sorted(input_view.rglob("fuse.py"), key=lambda p: len(str(p)))
    gl_hits = sorted(input_view.rglob("gl_runner.py"), key=lambda p: len(str(p)))
    ice_pkg = str(ice_hits[0].parent)
    gl_pkg = str(gl_hits[0].parent)
    for p in (ice_pkg, gl_pkg):
        if p not in sys.path:
            sys.path.insert(0, p)
    import fuse as ice_fuse
    import gl_fuse

    test_df = pd.read_parquet(comp_dir / "test.parquet")
    f_cache: Dict[str, str] = {}
    cands_by_mid: Dict[str, List[str]] = {}
    for mid, cands in lists.items():
        top25 = cands[:25]
        if len(top25) < 2:
            continue
        fms = [_formula_of(s, f_cache) for s in top25]
        ic = ice_fuse.ice_candidates(top25, fms, top_n=25)
        if ic:
            cands_by_mid[mid] = ic

    items_cov = ice_fuse.build_ice_input(test_df, cands_by_mid, covered_only=True)
    items_all = ice_fuse.build_ice_input(test_df, cands_by_mid, covered_only=False)
    gl_items, st = ns["_fw_gl_items"](items_cov, items_all, policy)
    print(f"[gl_policy={policy}] stats={st}", flush=True)
    gl_out = gl_fuse.run_gl(
        gl_pkg,
        gl_items,
        workdir=str(work_dir / f"gl_work_{policy}"),
        device="cuda:0",
        budget_s=1500.0,
        site=str(work_dir / "ice_site"),
        wheels=os.path.join(ice_pkg, "wheels"),
        grace_s=120.0,
    )
    out_json.write_text(json.dumps(gl_out))
    return gl_out


def write_lists_csv(sample_df: pd.DataFrame, lists: Dict[str, List[str]], out_csv: Path) -> Path:
    out_df = sample_df[["molecule_id"]].copy()
    out_df["smiles"] = [";".join(lists[str(m)][:25]) for m in out_df["molecule_id"]]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_csv


def run_e1_and_e2(
    work_dir: Path,
    gt_parquet: Path,
    nb_path: Path,
    out_dir: Path,
    run_e2: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    input_view = work_dir / "_input_view"
    comp_dir = input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    sample_df = pd.read_csv(work_dir / "submission.csv", dtype=str, keep_default_na=False)
    weak_ids = compute_weak_group(work_dir, comp_dir)
    print(f"[E1/E2] weak={len(weak_ids)} / {len(sample_df)} molecules", flush=True)

    pre_ov_df = pd.read_csv(work_dir / "submission_pre_overlay.csv", dtype=str, keep_default_na=False)
    pre_ov_lists = {str(m): [t for t in s.split(";") if t] for m, s in zip(pre_ov_df.molecule_id, pre_ov_df.smiles)}
    xu_csv = work_dir / "submission.csv"

    analog_cands = json.loads((work_dir / "analog_cands.json").read_text())
    ice_out = json.loads((work_dir / "ice_work" / "ice_out.json").read_text())
    gl_out = json.loads((work_dir / "gl_work" / "gl_out.json").read_text())

    # Precompute Overlay variants
    ov_fc = compute_overlay_dict(pre_ov_df, nb_path, input_view, comp_dir, mode="formula_consensus", scale=1.35)
    ov_cc = compute_overlay_dict(pre_ov_df, nb_path, input_view, comp_dir, mode="corroborated_challenger", scale=1.35)
    ov_sa = compute_overlay_dict(pre_ov_df, nb_path, input_view, comp_dir, mode="source_agreement", scale=1.35)
    # E1d3: formula_consensus ordering on Ranks 2-25, but Rank 1 only changes if corroborated_challenger approves it!
    ov_fc_isomerguard = {
        mid: (ov_fc[mid] if ov_fc[mid][0] == ov_cc[mid][0] else [pre_ov_lists[mid][0]] + [s for s in ov_fc[mid] if s != pre_ov_lists[mid][0]])
        for mid in pre_ov_lists
    }

    # Standard AN2 on ov_fc
    an2_fc, an2_map_fc = apply_an2_to_lists(ov_fc, analog_cands, work_dir, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
    # Safe AN3 on weak molecules only (starting from pre_ov_lists, Ranks 1-2 locked!)
    weak_an3, _ = apply_an2_to_lists(pre_ov_lists, analog_cands, work_dir, direct_tau=0.80, min_pred=0.0, top_share=0.35, slot=3, only_mids=weak_ids)

    # Standard unlocked ICE+GL on an2_fc (= 0.521 pre-STRAT)
    icegl_std = apply_icegl_rerank(an2_fc, input_view, [ice_out, gl_out], [0.5, 0.5])
    # Rank-1 locked ICE+GL on pre_ov_lists (for weak molecules!)
    icegl_pre_keep1 = apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out], [0.5, 0.5], keep1_mids=set(pre_ov_lists.keys()))
    icegl_weak_an3_keep1 = apply_icegl_rerank(weak_an3, input_view, [ice_out, gl_out], [0.5, 0.5], keep1_mids=set(pre_ov_lists.keys()))

    trials = {}

    def record(name: str, lists: Dict[str, List[str]]):
        p = write_lists_csv(sample_df, lists, out_dir / f"{name}.csv")
        ev = evaluate_phase5(p, gt_parquet, weak_ids=weak_ids)
        pb = paired_compare(p, xu_csv, gt_parquet, weak_ids=weak_ids, n_boot=2000)
        trials[name] = {"eval": ev, "paired_vs_xu0524": pb}
        va, vn = ev["val_all"], ev["val_true_np"]
        da, dn = pb["val_all"], pb["val_true_np"]
        print(
            f"  [{name:<30s}] val_all={va['mrr25']:.4f} ({da['delta']:+.4f}, p={da['p_le_0']:.3f})"
            f" | true_np={vn['mrr25']:.4f} ({dn['delta']:+.4f}, p={dn['p_le_0']:.3f})"
            f" | weak={ev['by_stratum']['weak']['mrr25']:.4f} nonweak={ev['by_stratum']['nonweak']['mrr25']:.4f}",
            flush=True,
        )

    # Baseline check: verify replay matches submission.csv exactly
    xu_replay = {m: (pre_ov_lists[m] if m in weak_ids else icegl_std[m]) for m in pre_ov_lists}
    record("E0_xu0524_replay", xu_replay)

    # E1a: weak gets Rank-1-locked ICE+GL on Ranks 2-25 (skipping Overlay/AN2); nonweak keeps xu0524
    e1a = {m: (icegl_pre_keep1[m] if m in weak_ids else icegl_std[m]) for m in pre_ov_lists}
    record("E1a_weak_keep1_icegl", e1a)

    # E1b: E1a + safe AN2 insert at Rank 3 on weak molecules (pred >= 0.0, top 35%, Ranks 1-2 untouched)
    e1b = {m: (icegl_weak_an3_keep1[m] if m in weak_ids else icegl_std[m]) for m in pre_ov_lists}
    record("E1b_weak_keep1_icegl_an3", e1b)

    # E1b2: pre_ov + AN3 (no ICE+GL on weak) vs E1a
    e1b2 = {m: (weak_an3[m] if m in weak_ids else icegl_std[m]) for m in pre_ov_lists}
    record("E1b2_weak_preov_an3", e1b2)

    # E1c: Keyed AN2 challenger on nonweak (keep1 on nonweak except AN2 challenger, loser moved to rank 6 or 25)
    e1c_keep1_r6 = apply_icegl_rerank(an2_fc, input_view, [ice_out, gl_out], [0.5, 0.5], keep1_mids=set(pre_ov_lists.keys()) - weak_ids, an2_challenger_map=an2_map_fc, an2_loser_pos=6)
    record("E1c_nonweak_keyed_chall_r6", {m: (pre_ov_lists[m] if m in weak_ids else e1c_keep1_r6[m]) for m in pre_ov_lists})

    # E1d: nonweak Overlay Rank-1 guard (corroborated_challenger / source_agreement)
    an2_cc, _ = apply_an2_to_lists(ov_cc, analog_cands, work_dir, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
    icegl_cc = apply_icegl_rerank(an2_cc, input_view, [ice_out, gl_out], [0.5, 0.5])
    record("E1d_nonweak_ov_corrob", {m: (pre_ov_lists[m] if m in weak_ids else icegl_cc[m]) for m in pre_ov_lists})

    an2_sa, _ = apply_an2_to_lists(ov_sa, analog_cands, work_dir, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
    icegl_sa = apply_icegl_rerank(an2_sa, input_view, [ice_out, gl_out], [0.5, 0.5])
    record("E1d2_nonweak_ov_srcagree", {m: (pre_ov_lists[m] if m in weak_ids else icegl_sa[m]) for m in pre_ov_lists})

    an2_fcig, _ = apply_an2_to_lists(ov_fc_isomerguard, analog_cands, work_dir, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
    icegl_fcig = apply_icegl_rerank(an2_fcig, input_view, [ice_out, gl_out], [0.5, 0.5])
    record("E1d3_nonweak_ov_fc_isomerguard", {m: (pre_ov_lists[m] if m in weak_ids else icegl_fcig[m]) for m in pre_ov_lists})

    # Also test nonweak keep1=True (without AN2 challenger) vs free ICE+GL
    icegl_nw_keep1 = apply_icegl_rerank(an2_fc, input_view, [ice_out, gl_out], [0.5, 0.5], keep1_mids=set(pre_ov_lists.keys()))
    record("E1e_nonweak_keep1_icegl", {m: (pre_ov_lists[m] if m in weak_ids else icegl_nw_keep1[m]) for m in pre_ov_lists})

    if run_e2:
        gl_n1 = run_gl_policy(work_dir, input_view, comp_dir, nb_path, an2_fc, "N1", out_dir / "gl_out_N1.json")
        gl_h1n1 = run_gl_policy(work_dir, input_view, comp_dir, nb_path, an2_fc, "H1N1", out_dir / "gl_out_H1N1.json")
        frag_sc = compute_frag_scores_for_work(work_dir, comp_dir, an2_fc, out_dir / "frag_scores.json")

        for tag, gdict in [("N1", gl_n1), ("H1N1", gl_h1n1)]:
            icegl_p = apply_icegl_rerank(an2_fc, input_view, [ice_out, gdict], [0.5, 0.5])
            record(f"E2a_gl_{tag}_strat", {m: (pre_ov_lists[m] if m in weak_ids else icegl_p[m]) for m in pre_ov_lists})

        for flam in (0.15, 0.25, 0.35):
            # E2b: [ice, gl, frag] across all lists (with weak keep1, nonweak free)
            icegl_f_nw = apply_icegl_rerank(an2_fc, input_view, [ice_out, gl_out, frag_sc], [0.5, 0.5, flam])
            icegl_f_wk = apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out, frag_sc], [0.5, 0.5, flam], keep1_mids=weak_ids)
            record(f"E2b_frag_all_l{flam}", {m: (pre_ov_lists[m] if m in weak_ids else icegl_f_nw[m]) for m in pre_ov_lists})
            record(f"E2b_frag_both_l{flam}", {m: (icegl_f_wk[m] if m in weak_ids else icegl_f_nw[m]) for m in pre_ov_lists})

        # E2c: frag ONLY when GLACIER has < 2 scored candidates (e.g., negative mode [M-H]- / [M+CH2O2-H]-)
        frag_uncov = {
            mid: sc
            for mid, sc in frag_sc.items()
            if sum(v is not None for v in (gl_out.get(mid) or {}).values()) < 2
        }
        for flam in (0.25, 0.40):
            icegl_fu = apply_icegl_rerank(an2_fc, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, flam])
            record(f"E2c_frag_gluncov_l{flam}", {m: (pre_ov_lists[m] if m in weak_ids else icegl_fu[m]) for m in pre_ov_lists})

    (out_dir / "e1_e2_trials.json").write_text(json.dumps(trials, indent=2) + "\n")
    return trials


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--gt-parquet", type=Path, required=True)
    ap.add_argument("--nb-path", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_xu_0524.ipynb")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-e2", action="store_true")
    ap.add_argument("--gpu-log", type=Path, default=None)
    args = ap.parse_args()
    if args.gpu_log and not args.skip_e2:
        with GPUMonitor(args.gpu_log.resolve(), interval_sec=5):
            run_e1_and_e2(args.work_dir.resolve(), args.gt_parquet.resolve(), args.nb_path.resolve(), args.out_dir.resolve(), run_e2=True)
    else:
        run_e1_and_e2(args.work_dir.resolve(), args.gt_parquet.resolve(), args.nb_path.resolve(), args.out_dir.resolve(), run_e2=not args.skip_e2)


if __name__ == "__main__":
    main()
