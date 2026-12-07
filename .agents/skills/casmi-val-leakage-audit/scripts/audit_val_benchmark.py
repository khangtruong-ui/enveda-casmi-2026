"""Audit the `ext_unseen_300` validation panel (N=271) for leakage and LB mismatch.

Rebuilds the exact Phase-4/5 panel selection from `src/eval_phase4_benchmark.py`
(same filters, seeds and order; pool/PubChem regime flags are skipped because
they do not affect membership), then measures:

  1. Structure overlap of the panel truths with every reference library that the
     inference pipeline searches at test time (GNPS ExtLib Source A, MassBank).
  2. A faithful emulation of the notebook's ExtLib overlay (`calc_cosine`,
     10 ppm + 0.002 precursor window, same polarity, K>=4 matched peaks,
     TAU=0.80 -> rank-1 promotion) on the panel and on the closest hidden-test
     proxy we have (`enveda-np-examples`, timsTOF biological NPs) plus a
     random `enveda-180` sample.
  3. Distribution shift (instrument, adduct, CE, spectra/molecule, peaks) vs
     public `test.parquet` and `enveda-np-examples`.
  4. Tautomer leniency of the local scorer (canonical vs raw ik14).
  5. Local-val vs Public-LB concordance from recorded results.

Usage:
  python .agents/skills/casmi-val-leakage-audit/scripts/audit_val_benchmark.py \
      --data /workspace/audit_data --out results/val_audit.json
CPU only, ~10-20 min, <6 GB RAM. Needs: competition/, extlib_gnps/,
extlib_massbank/, fraghub_novel/, np_knowledge/, v2pool/train_structs.parquet.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parents[4]

TEST_ADDUCTS = {"[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-"}
ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466812, "[M-H]-": -1.007276466812, "[M+CH2O2-H]-": 44.998201,
    "[M+Na]+": 22.989220702, "[M+NH4]+": 18.033825553, "[M+K]+": 38.963158, "[M+Cl]-": 34.969402,
}
_TAUT = rdMolStandardize.TautomerEnumerator()


def raw_ik14(smi):
    try:
        m = Chem.MolFromSmiles(str(smi))
        k = Chem.MolToInchiKey(m)[:14] if m is not None else ""
        return k if len(k) == 14 else None
    except Exception:
        return None


def canonical_ik14(smi):
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        m = _TAUT.Canonicalize(m)
        k = Chem.MolToInchiKey(m)[:14]
        return k if len(k) == 14 else None
    except Exception:
        return None


# --------------------------------------------------------------------------- panel rebuild
def rebuild_panel(D: Path, seed: int = 42):
    tr = pq.read_table(D / "competition/train.parquet", columns=["inchikey14"]).to_pandas()
    train_iks = set(tr["inchikey14"].dropna().astype(str))
    ts = D / "v2pool/train_structs.parquet"
    if ts.is_file():
        t2 = pd.read_parquet(ts, columns=["key", "inchikey14"])
        train_iks |= set(t2["key"].dropna().astype(str)) | set(t2["inchikey14"].dropna().astype(str))
    seen, gt, specs_by = set(), [], {}

    def add(mid, cohort, smi, specs, sk=None):
        r, c = raw_ik14(smi), canonical_ik14(smi)
        if not r or not c or r in train_iks or c in train_iks or (sk and sk in train_iks):
            return False
        if c in seen or r in seen:
            return False
        seen.update([c, r])
        gt.append(dict(molecule_id=mid, cohort=cohort, truth_smiles=smi, truth_ik14=c, truth_score_key=r, n_spectra=len(specs)))
        specs_by[mid] = specs
        return True

    ext = pd.read_parquet(D / "np_knowledge/external_reference_spectra/external_delta.parquet")
    ext = ext[(~ext["in_train_structure"]) & ext["adduct"].isin(TEST_ADDUCTS)]
    for sk, g in ext.groupby("scorer_key", sort=True):
        specs = []
        for _, r in g.iloc[:12].iterrows():
            nm = float(r["precursor_mz"]) - ADDUCT_DELTAS[r["adduct"]]
            mz, it = np.asarray(r["ms2_mzs"], float), np.asarray(r["ms2_normalized_intensities"], float)
            if not np.isfinite(nm) or nm <= 0 or len(mz) < 3 or it.max() <= 0:
                continue
            specs.append(dict(mz=mz, it=it / it.max(), mode=1 if str(r["ionization_mode"]).lower().startswith("pos") else -1,
                              adduct=r["adduct"], prec=float(r["precursor_mz"]), nm=nm, instrument=str(r["instrument_type"]),
                              ce=r["collision_energy_ev"]))
        if specs:
            add(f"ext_{sk}", "ext_unseen_np", str(g["smiles"].iloc[0]), specs, sk=str(sk))

    mb = pd.read_parquet(D / "extlib_massbank/spectra.parquet")
    mb["adduct_norm"] = mb["adduct"].replace({"[M+HCOO]-": "[M+CH2O2-H]-", "[M+CH3COO]-": "[M+C2H4O2-H]-", "[M+CH3COOH-H]-": "[M+C2H4O2-H]-"})
    mb["ik14"] = mb["inchikey"].astype(str).str[:14]
    sub = mb[(~mb["ik14"].isin(train_iks)) & mb["adduct_norm"].isin(TEST_ADDUCTS) & mb["exact_mass"].between(180, 600) & (mb["num_peaks"] >= 4)]
    iks = sorted(sub["ik14"].unique().tolist())
    np.random.default_rng(seed + 101).shuffle(iks)
    by = {k: g for k, g in sub.groupby("ik14", sort=False)}
    val_mb_iks, n = set(), 0
    for ik in iks:
        if n >= 120:
            break
        g = by[ik]
        specs = []
        for _, r in g.iloc[:12].iterrows():
            ad = r["adduct_norm"]
            nm, em = float(r["precursor_mz"]) - ADDUCT_DELTAS[ad], float(r["exact_mass"])
            if not np.isfinite(nm) or nm <= 0 or abs(nm - em) / max(em, 1) * 1e6 > 20:
                continue
            mz, it = np.asarray(r["mzs"], float), np.asarray(r["intensities"], float)
            if len(mz) < 4 or it.max() <= 0:
                continue
            specs.append(dict(mz=mz, it=it / it.max(), mode=1 if str(r["ion_mode"]).upper().startswith("POS") else -1,
                              adduct=ad, prec=float(r["precursor_mz"]), nm=nm, instrument=str(r["instrument_type"]), ce=None))
        if specs and add(f"mb_{ik}", "massbank_unseen", str(g["smiles"].iloc[0]), specs, sk=ik):
            n += 1
            val_mb_iks.add(ik)

    fm = pd.read_parquet(D / "fraghub_novel/meta.parquet")
    pk = np.load(D / "fraghub_novel/peaks.npz")
    fmz, fit, foff = pk["flat_mz"], pk["flat_it"], pk["offsets"]
    fm["row_idx"] = np.arange(len(fm))
    fs = fm[(~fm["inchikey14"].astype(str).isin(train_iks)) & (fm["npeaks"] >= 4) & fm["precursor_mz"].between(180, 600)]
    fiks = sorted(fs["inchikey14"].astype(str).unique().tolist())
    pool = np.random.default_rng(seed + 202).choice(fiks, size=min(2500, len(fiks)), replace=False).tolist()
    fby = {k: g for k, g in fs[fs["inchikey14"].astype(str).isin(set(pool))].groupby("inchikey14", sort=False)}
    n = 0
    for ik in pool:
        if n >= 100:
            break
        g = fby.get(ik)
        if g is None:
            continue
        smi = str(g["smiles"].iloc[0])
        m0 = Chem.MolFromSmiles(smi)
        if m0 is None:
            continue
        em = Descriptors.ExactMolWt(m0)
        if not 180 <= em <= 600:
            continue
        specs = []
        for _, r in g.iloc[:12].iterrows():
            pol = 1 if str(r["ionmode"]).lower().startswith("pos") else -1
            prec = float(r["precursor_mz"])
            exp = em + (1.00727645217 if pol > 0 else -1.00727645217)
            if abs(prec - exp) / exp * 1e6 > 10:
                continue
            a, b = int(foff[r["row_idx"]]), int(foff[r["row_idx"] + 1])
            if b - a < 4:
                continue
            it = np.asarray(fit[a:b], float)
            if it.max() <= 0:
                continue
            specs.append(dict(mz=np.asarray(fmz[a:b], float), it=it / it.max(), mode=pol, adduct="[M+H]+" if pol > 0 else "[M-H]-",
                              prec=prec, nm=em, instrument="QTOF(assumed)", ce=None, fh_source=str(r["source"])))
        if specs and add(f"fh_{ik}", "fraghub_unseen", smi, specs, sk=ik):
            n += 1
    gt = pd.DataFrame(gt)
    drop = val_mb_iks | set(gt.truth_ik14) | set(gt.truth_score_key)
    return gt, specs_by, mb, drop


# --------------------------------------------------------------------------- ExtLib emulation
def calc_cosine(qm, qi, rm, ri, tol=0.015):
    """Verbatim port of the notebook's greedy matched-peak cosine (sqrt intensities)."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, "left")
    j1 = np.searchsorted(rm, qm + tol, "right")
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += p; n += 1
    return float(s), n


class RefLib:
    def __init__(self, D: Path, mb: pd.DataFrame, mb_drop: set | None):
        m = pd.read_parquet(D / "extlib_gnps/ext_meta.parquet")
        emz = np.load(D / "extlib_gnps/ext_mz.npy", mmap_mode="r")
        ein = np.load(D / "extlib_gnps/ext_in.npy", mmap_mode="r")
        prec = [m["precursor_mz"].to_numpy(float)]
        mode = [np.where(m["ionization_mode"].astype(str).str.lower().str.startswith("pos"), 1, -1)]
        ik = [m["inchikey14"].astype(str).to_numpy()]
        src = [np.array(["gnps:" + s for s in m["source_library"].astype(str)])]
        peaks = []
        for i in range(len(m)):
            mzr = np.asarray(emz[i], float); k = mzr > 0
            peaks.append((mzr[k], np.asarray(ein[i], float)[k] ** 2))  # ext_in = sqrt(I/max)
        mbs = mb if mb_drop is None else mb[~mb["ik14"].isin(mb_drop)]
        prec.append(mbs["precursor_mz"].to_numpy(float))
        mode.append(np.where(mbs["ion_mode"].astype(str).str.upper().str.startswith("POS"), 1, -1))
        ik.append(mbs["ik14"].astype(str).to_numpy())
        src.append(np.array(["massbank"] * len(mbs)))
        for a, b in zip(mbs["mzs"], mbs["intensities"]):
            a, b = np.asarray(a, float), np.asarray(b, float)
            o = np.argsort(a)
            peaks.append((a[o], b[o] / max(b.max(), 1e-12)))
        self.prec, self.mode = np.concatenate(prec), np.concatenate(mode)
        self.ik, self.src = np.concatenate(ik), np.concatenate(src)
        o = np.argsort(self.prec, kind="stable")
        self.prec, self.mode, self.ik, self.src = self.prec[o], self.mode[o], self.ik[o], self.src[o]
        self.peaks = [peaks[i] for i in o]
        self.ik_set = set(self.ik)

    def best_match(self, specs, K=4):
        best = (0.0, 0, None, None)
        for q in specs:
            o = np.argsort(q["mz"]); qm, qi = q["mz"][o], q["it"][o]
            tol = q["prec"] * 10e-6 + 0.002
            lo, hi = np.searchsorted(self.prec, q["prec"] - tol), np.searchsorted(self.prec, q["prec"] + tol, "right")
            for r in range(lo, hi):
                if self.mode[r] != q["mode"]:
                    continue
                cos, n = calc_cosine(qm, qi, *self.peaks[r])
                if n >= K and cos > best[0]:
                    best = (cos, n, self.ik[r], self.src[r])
        return best


def extlib_stats(lib: RefLib, rows, label):
    """rows: list of (truth_raw_ik14, truth_can_ik14, specs)."""
    out = dict(n=len(rows), truth_in_lib=0, hit_any_tau80=0, hit_truth_tau80=0, hit_wrong_tau80=0, hit_truth_cos_ge_0p99=0, src_of_truth_hits=Counter())
    for raw, can, specs in rows:
        out["truth_in_lib"] += int(raw in lib.ik_set or can in lib.ik_set)
        cos, n, ik, src = lib.best_match(specs)
        if cos >= 0.80:
            out["hit_any_tau80"] += 1
            if ik in (raw, can):
                out["hit_truth_tau80"] += 1
                out["src_of_truth_hits"][str(src).split("-PARTITION")[0]] += 1
                out["hit_truth_cos_ge_0p99"] += int(cos >= 0.99)
            else:
                out["hit_wrong_tau80"] += 1
    n = max(out["n"], 1)
    for k in ("truth_in_lib", "hit_any_tau80", "hit_truth_tau80", "hit_wrong_tau80", "hit_truth_cos_ge_0p99"):
        out[k + "_frac"] = round(out[k] / n, 4)
    out["src_of_truth_hits"] = dict(out["src_of_truth_hits"].most_common())
    print(f"  [{label}] " + json.dumps({k: v for k, v in out.items() if k.endswith('_frac') or k == 'n'}), flush=True)
    return out


def train_rows(D: Path, lib_name: str, n_mols: int | None, seed=0):
    t = pq.read_table(D / "competition/train.parquet", filters=[("ingest_lib", "=", lib_name)],
                      columns=["inchikey14", "normalized_smiles", "adduct", "ionization_mode", "instrument_type", "precursor_mz",
                               "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]).to_pandas()
    iks = sorted(t["inchikey14"].unique())
    if n_mols and len(iks) > n_mols:
        iks = sorted(np.random.default_rng(seed).choice(iks, n_mols, replace=False))
    t = t[t["inchikey14"].isin(set(iks))]
    rows, specs_by = [], {}
    for ik, g in t.groupby("inchikey14"):
        specs = []
        for _, r in g.iloc[:12].iterrows():
            mz, it = np.asarray(r["ms2_mzs"], float), np.asarray(r["ms2_normalized_intensities"], float)
            if len(mz) < 3 or it.max() <= 0:
                continue
            specs.append(dict(mz=mz, it=it / it.max(), mode=1 if str(r["ionization_mode"]).startswith("pos") else -1, adduct=r["adduct"],
                              prec=float(r["precursor_mz"]), instrument=r["instrument_type"], ce=r["collision_energy_ev"]))
        if specs:
            rows.append((ik, canonical_ik14(g["normalized_smiles"].iloc[0]) or ik, specs))
            specs_by[ik] = specs
    return rows, specs_by


def dist_profile(specs_by: dict, mol_smiles: dict | None = None):
    sp = [s for v in specs_by.values() for s in v]
    ce_ok = [s["ce"] is not None and np.size(s["ce"]) > 0 and np.all(np.isfinite(np.asarray(s["ce"], float))) for s in sp]
    return dict(
        n_mols=len(specs_by), n_spectra=len(sp),
        spectra_per_mol_mean=round(len(sp) / max(len(specs_by), 1), 2),
        frac_positive=round(float(np.mean([s["mode"] > 0 for s in sp])), 3),
        frac_ce_known=round(float(np.mean(ce_ok)), 3),
        peaks_median=float(np.median([len(s["mz"]) for s in sp])),
        prec_mz_median=round(float(np.median([s["prec"] for s in sp])), 1),
        top_instruments=dict(Counter(str(s["instrument"]) for s in sp).most_common(4)),
        top_adducts=dict(Counter(str(s["adduct"]) for s in sp).most_common(4)),
    )


# --------------------------------------------------------------------------- LB concordance
LB_POINTS = [  # (label, local val_all on ext_unseen_300, public LB) — from results/*.json and PR bodies
    ("lineage 01 baseline_0465", 0.4369, 0.465),
    ("lineage 02 public_0466", 0.4361, 0.466),
    ("lineage 18 before_agree (0.512 nb)", 0.6490, 0.512),
    ("lineage 19 pre_overlay (0.517 nb)", 0.6490, 0.517),
    ("lineage 22 pre_strat (0.521 nb)", 0.6510, 0.521),
    ("xuchentao 0524 final", 0.6445, 0.524),
    ("banany338 0522", 0.6436, 0.522),
    ("repo PR3/PR4 submission (0.502)", 0.6777, 0.502),
    ("repo PR5 P5_CombF (0.520, user-reported)", 0.6589, 0.520),
]


def concordance():
    from scipy.stats import spearmanr, kendalltau
    loc = np.array([p[1] for p in LB_POINTS]); lb = np.array([p[2] for p in LB_POINTS])
    late = loc > 0.6  # post-ExtLib regime: where every PR3-PR5 decision was made
    res = dict(points=[dict(label=a, local=b, lb=c) for a, b, c in LB_POINTS])
    for name, m in (("all", np.ones_like(late)), ("post_extlib_only", late)):
        rho, p = spearmanr(loc[m], lb[m]); tau, pt = kendalltau(loc[m], lb[m])
        res[name] = dict(n=int(m.sum()), spearman=round(float(rho), 3), spearman_p=round(float(p), 4), kendall=round(float(tau), 3))
    # pairwise sign agreement of decisions among post-ExtLib points
    idx = np.where(late)[0]; agree = tot = 0
    for i in idx:
        for j in idx:
            if i < j and loc[i] != loc[j] and lb[i] != lb[j]:
                tot += 1; agree += int(np.sign(loc[i] - loc[j]) == np.sign(lb[i] - lb[j]))
    res["post_extlib_pairwise_sign_agreement"] = f"{agree}/{tot}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/workspace/audit_data"))
    ap.add_argument("--out", type=Path, default=REPO / "results/val_audit.json")
    ap.add_argument("--enveda180-sample", type=int, default=300)
    a = ap.parse_args()
    t0 = time.time(); D = a.data; R = {}

    print("[1] concordance", flush=True); R["lb_concordance"] = concordance(); print(json.dumps(R["lb_concordance"], indent=1))

    print("[2] rebuilding panel", flush=True)
    gt, specs_by, mb, mb_drop = rebuild_panel(D)
    R["panel"] = dict(n=len(gt), by_cohort=gt.cohort.value_counts().to_dict(), n_spectra=int(gt.n_spectra.sum()),
                      matches_recorded_N271=bool(len(gt) == 271 and int(gt.n_spectra.sum()) == 1219))
    print(R["panel"], flush=True)
    gt.to_parquet(D / "rebuilt_ext_unseen_gt.parquet", index=False)

    print("[3] tautomer leniency", flush=True)
    R["tautomer"] = dict(truth_canonical_ne_raw=int((gt.truth_ik14 != gt.truth_score_key).sum()), n=len(gt))

    print("[4] structure overlap with inference-time libraries", flush=True)
    gm = pd.read_parquet(D / "extlib_gnps/ext_meta.parquet", columns=["inchikey14", "source_library"])
    g_iks = set(gm.inchikey14.astype(str)); mb_iks = set(mb.ik14); mbnv = mb_iks - mb_drop
    fh_all = set(pd.read_parquet(D / "fraghub_novel/meta.parquet", columns=["inchikey14"]).inchikey14.astype(str))
    ov = {}
    for coh, g in gt.groupby("cohort"):
        keys = [{r, c} for r, c in zip(g.truth_score_key, g.truth_ik14)]
        ov[coh] = dict(n=len(g), in_gnps_extlib=sum(bool(k & g_iks) for k in keys), in_massbank_full=sum(bool(k & mb_iks) for k in keys),
                       in_massbank_no_val=sum(bool(k & mbnv) for k in keys), in_fraghub_refs=sum(bool(k & fh_all) for k in keys))
    R["structure_overlap"] = ov; print(json.dumps(ov, indent=1), flush=True)
    if "fh_source" in next(iter(v for k, v in specs_by.items() if k.startswith("fh_")))[0]:
        R["fraghub_val_spectrum_sources"] = dict(Counter(s["fh_source"] for k, v in specs_by.items() if k.startswith("fh_") for s in v))

    print("[5] ExtLib overlay emulation", flush=True)
    lib_local = RefLib(D, mb, mb_drop)   # what the local harness used (GNPS full + massbank_no_val)
    # Clean subset: truth structure absent from every library the local harness searched
    leaked = [bool({r, c} & lib_local.ik_set) for r, c in zip(gt.truth_score_key, gt.truth_ik14)]
    gt["truth_in_local_extlib"] = leaked
    clean = gt.loc[~gt.truth_in_local_extlib, ["molecule_id", "cohort"]]
    R["clean_subset"] = dict(n=len(clean), by_cohort=clean.cohort.value_counts().to_dict(),
                             note="molecules whose truth ik14 is NOT in GNPS ExtLib or massbank_no_val; score late-stage changes on these")
    (a.out.parent / "val_clean_subset_ids.json").write_text(json.dumps(sorted(clean.molecule_id.tolist()), indent=0) + "\n")
    gt.to_parquet(D / "rebuilt_ext_unseen_gt.parquet", index=False)
    ext = {}
    for coh, g in gt.groupby("cohort"):
        ext[coh] = extlib_stats(lib_local, [(r, c, specs_by[m]) for m, r, c in zip(g.molecule_id, g.truth_score_key, g.truth_ik14)], f"val/{coh}")
    ext["val_all"] = extlib_stats(lib_local, [(r, c, specs_by[m]) for m, r, c in zip(gt.molecule_id, gt.truth_score_key, gt.truth_ik14)], "val/all")
    del lib_local
    lib_kaggle = RefLib(D, mb, None)     # what Kaggle uses (GNPS full + full MassBank)
    np_rows, np_specs = train_rows(D, "enveda-np-examples", None)
    ext["proxy_enveda_np_examples"] = extlib_stats(lib_kaggle, np_rows, "proxy/enveda-np-examples")
    e_rows, e_specs = train_rows(D, "enveda-180", a.enveda180_sample, seed=7)
    ext["proxy_enveda180_sample"] = extlib_stats(lib_kaggle, e_rows, "proxy/enveda-180 sample")
    R["extlib_emulation"] = ext

    print("[6] distribution shift", flush=True)
    t = pd.read_parquet(D / "competition/test.parquet")
    tspecs = {}
    for mid, g in t.groupby("molecule_id"):
        tspecs[mid] = [dict(mz=np.asarray(r.ms2_mzs), it=np.asarray(r.ms2_normalized_intensities), mode=1 if r.ionization_mode == "positive" else -1,
                            adduct=r.adduct, prec=r.precursor_mz, instrument=r.instrument_type, ce=r.collision_energy_ev) for r in g.itertuples()]
    R["distribution"] = {
        "public_test_parquet": dist_profile(tspecs),
        "proxy_enveda_np_examples": dist_profile(np_specs),
        **{f"val/{coh}": dist_profile({m: specs_by[m] for m in g.molecule_id}) for coh, g in gt.groupby("cohort")},
    }
    print(json.dumps(R["distribution"], indent=1), flush=True)

    R["elapsed_s"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(R, indent=2, default=str) + "\n")
    print(f"wrote {a.out} in {R['elapsed_s']}s")


if __name__ == "__main__":
    main()
