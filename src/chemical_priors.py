"""Phase 5 Chemical, Acquisition & Domain Priors (Leak-Free).

Implements:
  - Shared RDKit physicochemical + SMARTS + Morgan256 featurizer (multiprocessed)
  - Layer 5A: APRIOR (Adduct-Pattern LightGBM Prior with censoring adjustment)
  - Layer 5B: NPX (Natural-Product-Likeness LightGBM) & E180X 1.1 (Synthetic-Only Demotion)
  - Layer 5C: UNIQ 1.1 (Cross-Molecule Rank-1 Uniqueness) & FPNet Formula Guard Pilot
"""

from __future__ import annotations

import math
import pickle
import re
import time
from multiprocessing import Pool as MPool
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd


_SMARTS_DEFS = [
    ("cooh", "C(=O)[OX2H1]"),
    ("phenol", "[OX2H][c]"),
    ("aliph_oh", "[OX2H][CX4]"),
    ("prim_amine", "[NX3;H2;!$(NC=O)]"),
    ("sec_amine", "[NX3;H1;!$(NC=O);!$(Nc)]"),
    ("tert_amine", "[NX3;H0;!$(NC=O);!$(Nc);!$(N=O)]"),
    ("quat_n", "[NX4+]"),
    ("amide", "C(=O)[NX3]"),
    ("ester", "C(=O)O[C]"),
    ("ketone", "[CX3](=[OX1])([#6])[#6]"),
    ("aldehyde", "[CX3H1](=[OX1])[#6]"),
    ("sugar_ring", "[CR1]1[OR2][CR1]([OX2H])[CR1]([OX2H])[CR1]([OX2H])[CR1]1"),
    ("phosphate", "P(=O)([OX2])[OX2]"),
    ("sulfate", "OS(=O)(=O)[OX2]"),
    ("sulfonamide", "S(=O)(=O)[NX3]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
]
_ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
N_BASE_DESC = 16 + len(_ELEMENTS) + len(_SMARTS_DEFS)  # 16 + 10 + 16 = 42
N_MORGAN_256 = 256
N_TOTAL_FEATS = N_BASE_DESC + N_MORGAN_256  # 298

_W_INIT: Dict[str, object] = {}


def _init_feat_worker() -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _W_INIT["pats"] = [(nm, Chem.MolFromSmarts(sm)) for nm, sm in _SMARTS_DEFS]
    _W_INIT["mgen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_MORGAN_256)


def _featurize_one_smiles(smi: str) -> Optional[np.ndarray]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, GraphDescriptors, Lipinski, QED, rdMolDescriptors

    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    try:
        desc = [
            float(Descriptors.ExactMolWt(m)),
            float(Descriptors.MolLogP(m)),
            float(rdMolDescriptors.CalcTPSA(m)),
            float(Lipinski.NumHDonors(m)),
            float(Lipinski.NumHAcceptors(m)),
            float(Lipinski.NumRotatableBonds(m)),
            float(rdMolDescriptors.CalcFractionCSP3(m)),
            float(rdMolDescriptors.CalcNumRings(m)),
            float(rdMolDescriptors.CalcNumAromaticRings(m)),
            float(rdMolDescriptors.CalcNumAliphaticRings(m)),
            float(rdMolDescriptors.CalcNumSaturatedRings(m)),
            float(rdMolDescriptors.CalcNumHeteroatoms(m)),
            float(m.GetNumHeavyAtoms()),
            float(Chem.GetFormalCharge(m)),
            float(QED.qed(m)),
            float(GraphDescriptors.BertzCT(m)),
        ]
        # Element counts (include implicit H)
        m_h = Chem.AddHs(m)
        el_cnt = {e: 0.0 for e in _ELEMENTS}
        for a in m_h.GetAtoms():
            sym = a.GetSymbol()
            if sym in el_cnt:
                el_cnt[sym] += 1.0
        desc.extend(el_cnt[e] for e in _ELEMENTS)
        for _, pat in _W_INIT["pats"]:
            desc.append(float(len(m.GetSubstructMatches(pat))) if pat is not None else 0.0)

        fp = _W_INIT["mgen"].GetFingerprintAsNumPy(m).astype(np.float32)
        return np.concatenate([np.asarray(desc, dtype=np.float32), fp])
    except Exception:
        return None


def featurize_smiles_batch(smiles_list: Sequence[str], workers: int = 4) -> Dict[str, np.ndarray]:
    """Compute 298-dim RDKit descriptor + SMARTS + Morgan256 vector for unique valid SMILES."""
    uniq = sorted({s for s in smiles_list if isinstance(s, str) and s})
    if not uniq:
        return {}
    t0 = time.time()
    with MPool(workers, initializer=_init_feat_worker) as mp:
        res = mp.map(_featurize_one_smiles, uniq, chunksize=512)
    out = {s: v for s, v in zip(uniq, res) if v is not None}
    print(f"[ChemFeats] Featurized {len(out):,}/{len(uniq):,} unique SMILES in {time.time() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Layer 5A: APRIOR (Adduct-Pattern LightGBM Prior)
# ---------------------------------------------------------------------------
_AP_TARGETS = (
    "has_pos",
    "has_neg",
    "has_both",
    "has_mh",
    "has_m_minus_h",
    "has_na",
    "has_nh4",
    "has_fa",
    "has_h2o_loss",
)


def train_aprior_models(
    paths: dict,
    holdout_sids: Set[int],
    n_train: int = 80000,
    seed: int = 42,
    workers: int = 4,
    feat_cache: Optional[Dict[str, np.ndarray]] = None,
) -> dict:
    """Train leak-free APRIOR LightGBM classifiers excluding holdout_sids."""
    t0 = time.time()
    unified = Path(paths["unified_work"])
    meta = pd.read_parquet(unified / "spec_meta.parquet", columns=["sid", "mode", "adduct"])
    st = pd.read_parquet(unified / "train_structs.parquet", columns=["sid", "smiles"])
    st_smi = st.set_index("sid")["smiles"].to_dict()

    # Aggregate observed adduct flags per sid vectorised
    sids = meta["sid"].to_numpy(dtype=np.int64)
    modes = meta["mode"].to_numpy(dtype=np.int8)
    ads = meta["adduct"].astype(str).to_numpy()
    n_all = len(st)

    n_spec = np.bincount(sids, minlength=n_all)
    n_pos = np.bincount(sids[modes == 1], minlength=n_all)
    n_neg = np.bincount(sids[modes == -1], minlength=n_all)
    flags = {
        "has_pos": (n_pos > 0).astype(np.int8),
        "has_neg": (n_neg > 0).astype(np.int8),
        "has_both": ((n_pos > 0) & (n_neg > 0)).astype(np.int8),
        "has_mh": (np.bincount(sids[ads == "[M+H]+"], minlength=n_all) > 0).astype(np.int8),
        "has_m_minus_h": (np.bincount(sids[ads == "[M-H]-"], minlength=n_all) > 0).astype(np.int8),
        "has_na": (np.bincount(sids[ads == "[M+Na]+"], minlength=n_all) > 0).astype(np.int8),
        "has_nh4": (np.bincount(sids[ads == "[M+NH4]+"], minlength=n_all) > 0).astype(np.int8),
        "has_fa": (np.bincount(sids[(ads == "[M+CH2O2-H]-") | (ads == "[M+HCOO]-")], minlength=n_all) > 0).astype(np.int8),
        "has_h2o_loss": (np.bincount(sids[(ads == "[M-H2O+H]+") | (ads == "[M-H2O-H]-")], minlength=n_all) > 0).astype(np.int8),
    }

    # Prefer compounds with >=2 spectra (less observation censoring) and strictly exclude holdout_sids
    eligible = np.array(
        [s for s in range(n_all) if s not in holdout_sids and n_spec[s] >= 2 and isinstance(st_smi.get(s), str)],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    if len(eligible) > n_train:
        chosen = rng.choice(eligible, size=n_train, replace=False)
    else:
        chosen = eligible

    tr_smis = [st_smi[int(s)] for s in chosen]
    missing_smis = [s for s in tr_smis if feat_cache is None or s not in feat_cache]
    if missing_smis:
        new_f = featurize_smiles_batch(missing_smis, workers=workers)
        if feat_cache is not None:
            feat_cache.update(new_f)
        fmap = feat_cache if feat_cache is not None else new_f
    else:
        fmap = feat_cache  # type: ignore

    valid_idx = [i for i, sm in enumerate(tr_smis) if sm in fmap]
    chosen = chosen[valid_idx]
    X = np.stack([fmap[tr_smis[i]][:N_BASE_DESC] for i in valid_idx], axis=0).astype(np.float32)

    models: Dict[str, lgb.LGBMClassifier] = {}
    base_rates: Dict[str, float] = {}
    for tgt in _AP_TARGETS:
        y = flags[tgt][chosen].astype(np.int32)
        pos_rate = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        base_rates[tgt] = pos_rate
        clf = lgb.LGBMClassifier(
            n_estimators=250,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=workers,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(X, y)
        models[tgt] = clf

    print(
        f"[APRIOR] Trained {len(models)} LightGBM classifiers on {len(X):,} clean molecules "
        f"(excluded {len(holdout_sids)} holdout sids) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return dict(models=models, base_rates=base_rates)


def score_aprior_candidates(
    queries: Sequence[dict],
    lists_by_split: Dict[str, Dict[int, List[dict]]],
    ap_bundle: dict,
    feat_map: Dict[str, np.ndarray],
) -> Dict[str, Dict[int, np.ndarray]]:
    """Compute per-candidate APRIOR log-likelihood ratio vectors for every query/split."""
    # Precompute model predictions for all unique candidate SMILES in lists_by_split once
    all_smis = sorted({it["smiles"] for qmap in lists_by_split.values() for its in qmap.values() for it in its[:25] if it["smiles"] in feat_map})
    X_all = np.stack([feat_map[s][:N_BASE_DESC] for s in all_smis], axis=0).astype(np.float32)
    probs_by_tgt = {
        tgt: np.clip(clf.predict_proba(X_all)[:, 1], 0.01, 0.99)
        for tgt, clf in ap_bundle["models"].items()
    }
    smi_to_ix = {s: i for i, s in enumerate(all_smis)}
    base = ap_bundle["base_rates"]

    scores_by_split: Dict[str, Dict[int, np.ndarray]] = {}
    for sname, qmap in lists_by_split.items():
        scores_by_split[sname] = {}
        for qi, its in qmap.items():
            q = queries[qi]
            sps = q["spectra"]
            modes = {int(s.get("mode", 1)) for s in sps}
            ads = {str(s.get("adduct", "")) for s in sps}
            n_q = max(1, len(sps))
            rho = float(np.clip(n_q / 6.3, 0.3, 1.0))

            q_obs = {
                "has_pos": 1 if 1 in modes else 0,
                "has_neg": 1 if -1 in modes else 0,
                "has_both": 1 if (1 in modes and -1 in modes) else 0,
                "has_mh": 1 if "[M+H]+" in ads else 0,
                "has_m_minus_h": 1 if "[M-H]-" in ads else 0,
                "has_na": 1 if "[M+Na]+" in ads else 0,
                "has_nh4": 1 if "[M+NH4]+" in ads else 0,
                "has_fa": 1 if ("[M+CH2O2-H]-" in ads or "[M+HCOO]-" in ads) else 0,
                "has_h2o_loss": 1 if ("[M-H2O+H]+" in ads or "[M-H2O-H]-" in ads) else 0,
            }
            top = its[:25]
            vec = np.zeros(len(top), dtype=np.float64)
            idxs = [smi_to_ix.get(it["smiles"], -1) for it in top]
            valid_pos = [j for j, ix in enumerate(idxs) if ix >= 0]
            if valid_pos:
                ix_arr = np.asarray([idxs[j] for j in valid_pos], dtype=np.int64)
                llr = np.zeros(len(valid_pos), dtype=np.float64)
                for tgt, obs in q_obs.items():
                    p = probs_by_tgt[tgt][ix_arr]
                    b = float(np.clip(base[tgt], 0.01, 0.99))
                    if obs == 1:
                        llr += np.log(p / b)
                    else:
                        # Censored negative log-likelihood ratio
                        llr += np.log((rho * (1.0 - p) + (1.0 - rho)) / (rho * (1.0 - b) + (1.0 - rho)))
                vec[valid_pos] = llr
            scores_by_split[sname][qi] = vec
    return scores_by_split


# ---------------------------------------------------------------------------
# Layer 5B: NPX (Natural-Product-Likeness LightGBM) & E180X 1.1
# ---------------------------------------------------------------------------
def train_npx_model(
    paths: dict,
    holdout_keys: Set[str],
    holdout_iks: Set[str],
    n_per_class: int = 35000,
    seed: int = 42,
    workers: int = 4,
    feat_cache: Optional[Dict[str, np.ndarray]] = None,
) -> dict:
    """Train leak-free Natural-Product vs Synthetic screening LightGBM classifier."""
    import pickle as pkl
    t0 = time.time()
    unified = Path(paths["unified_work"])
    st = pd.read_parquet(unified / "train_structs.parquet", columns=["key", "inchikey14", "smiles", "libmask"])

    np_df = pd.read_parquet(Path(paths["np_knowledge"]) / "natural_products.parquet", columns=["ik14", "scorer_key", "smiles"])
    cm = pkl.load(open(Path(paths["coconut_candidates"]) / "coco_meta.pkl", "rb"))

    coco_keys = {str(k) for k in cm["keys"]}
    npk_keys = set(np_df["scorer_key"].astype(str)) | set(np_df["ik14"].astype(str))
    np_lib_mask = (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 9) | (1 << 10)

    # Positive NPs: COCONUT + np_knowledge + NP train libraries (strictly excluding holdouts)
    pos_smis: List[str] = []
    seen_pos_k: Set[str] = set()
    for k, sm in zip(np_df["scorer_key"].astype(str), np_df["smiles"].astype(str)):
        if k in holdout_keys or k in holdout_iks or k in seen_pos_k or not sm:
            continue
        seen_pos_k.add(k)
        pos_smis.append(sm)
    for k, sm in zip(cm["keys"], cm["smiles"]):
        ks = str(k)
        if ks in holdout_keys or ks in holdout_iks or ks in seen_pos_k or not sm:
            continue
        seen_pos_k.add(ks)
        pos_smis.append(str(sm))
    for r in st.itertuples(index=False):
        if (int(r.libmask) & np_lib_mask) != 0 and r.key not in holdout_keys and r.inchikey14 not in holdout_iks and r.key not in seen_pos_k:
            seen_pos_k.add(str(r.key))
            pos_smis.append(str(r.smiles))

    # Negative Synthetic: enveda-180 only (libmask == 1), NOT in COCONUT/NP knowledge
    neg_smis: List[str] = []
    for r in st.itertuples(index=False):
        if int(r.libmask) == 1 and r.key not in coco_keys and r.key not in npk_keys and r.key not in holdout_keys and r.inchikey14 not in holdout_iks:
            neg_smis.append(str(r.smiles))

    rng = np.random.default_rng(seed)
    pos_pick = rng.choice(len(pos_smis), size=min(n_per_class, len(pos_smis)), replace=False)
    neg_pick = rng.choice(len(neg_smis), size=min(n_per_class, len(neg_smis)), replace=False)
    tr_smis = [pos_smis[i] for i in pos_pick] + [neg_smis[i] for i in neg_pick]
    tr_y = np.concatenate([np.ones(len(pos_pick), dtype=np.int32), np.zeros(len(neg_pick), dtype=np.int32)])

    missing_smis = [s for s in tr_smis if feat_cache is None or s not in feat_cache]
    if missing_smis:
        new_f = featurize_smiles_batch(missing_smis, workers=workers)
        if feat_cache is not None:
            feat_cache.update(new_f)
        fmap = feat_cache if feat_cache is not None else new_f
    else:
        fmap = feat_cache  # type: ignore

    ok_idx = [i for i, s in enumerate(tr_smis) if s in fmap]
    X = np.stack([fmap[tr_smis[i]] for i in ok_idx], axis=0).astype(np.float32)
    y = tr_y[ok_idx]

    # 80/20 sanity AUC check before full fit on clean subset
    perm = rng.permutation(len(X))
    sp = int(0.8 * len(X))
    clf = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=7,
        num_leaves=63,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        n_jobs=workers,
        random_state=seed,
        verbose=-1,
    )
    clf.fit(X[perm[:sp]], y[perm[:sp]])
    val_p = clf.predict_proba(X[perm[sp:]])[:, 1]
    from sklearn.metrics import roc_auc_score

    auc = float(roc_auc_score(y[perm[sp:]], val_p))
    clf.fit(X, y)
    print(
        f"[NPX] Trained LightGBM (N={len(X):,}, clean internal AUC={auc:.4f}, excluded {len(holdout_keys)} holdout keys) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return dict(model=clf, val_auc=auc)


def build_e180x_synthetic_keys(paths: dict, train_structs: Optional[pd.DataFrame] = None) -> Set[str]:
    """E180X 1.1: Identify keys appearing ONLY in synthetic libraries (enveda-180/pluskal_ms2/drug_plus)
    and absent from COCONUT, natural_products.parquet, ChEBI/LMSD, and PubChemLite."""
    import pickle as pkl

    st = train_structs if train_structs is not None else pd.read_parquet(
        Path(paths["unified_work"]) / "train_structs.parquet", columns=["key", "inchikey14", "libmask"]
    )
    cm = pkl.load(open(Path(paths["coconut_candidates"]) / "coco_meta.pkl", "rb"))
    bm = pkl.load(open(Path(paths["bio_structures"]) / "bio_meta.pkl", "rb"))
    pm = pkl.load(open(Path(paths["pubchemlite"]) / "pubchemlite_meta.pkl", "rb"))
    np_df = pd.read_parquet(Path(paths["np_knowledge"]) / "natural_products.parquet", columns=["ik14", "scorer_key"])

    exempt: Set[str] = (
        {str(k) for k in cm["keys"]}
        | {str(k) for k in bm["keys"]}
        | {str(k) for k in pm["keys"]}
        | set(np_df["scorer_key"].astype(str))
        | set(np_df["ik14"].astype(str))
    )
    synth_bits = (1 << 0) | (1 << 1) | (1 << 8)  # enveda-180, pluskal_ms2, drug_plus
    np_bits = ~synth_bits

    out: Set[str] = set()
    for r in st.itertuples(index=False):
        lm = int(r.libmask)
        if lm == 0 or (lm & np_bits) != 0:
            continue
        # Only in synthetic libs; exempt if >=2 distinct libs overall? No, keep strict E180X 1.1 rule:
        # demote if ONLY in synthetic libs AND not in any NP/bio database
        k = str(r.key)
        ik = str(r.inchikey14)
        if k not in exempt and ik not in exempt:
            out.add(k)
    print(f"[E180X 1.1] Flagged {len(out):,} synthetic-only candidate keys", flush=True)
    return out


# ---------------------------------------------------------------------------
# Generic Top-K Prior Reranker & E180X Demotion & UNIQ 1.1 & Formula Guard
# ---------------------------------------------------------------------------
def apply_prior_rerank(
    items: List[dict],
    prior_scores: Sequence[float],
    lam: float = 0.5,
    keep1: bool = False,
    lib_max: float = 0.0,
    lib_lock_tau: float = 0.90,
    max_cand: int = 25,
) -> List[dict]:
    """Blend within-list rank score (-log(rank)) with standardized prior_scores on top-max_cand."""
    if len(items) < 2 or lam <= 0:
        return list(items)
    lock_n = 1 if (keep1 or lib_max >= lib_lock_tau) else 0
    top = list(items[:max_cand])
    sc = np.asarray(prior_scores[: len(top)], dtype=np.float64)
    if len(top) <= lock_n + 1 or np.std(sc) < 1e-8:
        return list(items)
    rk = -np.log(np.arange(1, len(top) + 1, dtype=np.float64))
    z_rk = (rk - rk.mean()) / (rk.std() + 1e-9)
    z_pr = (sc - sc.mean()) / (sc.std() + 1e-9)
    comb = z_rk + float(lam) * z_pr
    if lock_n > 0:
        tail = sorted(range(lock_n, len(top)), key=lambda j: comb[j], reverse=True)
        return top[:lock_n] + [top[j] for j in tail] + list(items[max_cand:])
    order = np.argsort(-comb, kind="stable")
    return [top[int(i)] for i in order] + list(items[max_cand:])


def apply_e180x_demotion(
    items: List[dict],
    synth_keys: Set[str],
    keep1: bool = False,
    lib_max: float = 0.0,
    lib_lock_tau: float = 0.90,
    max_cand: int = 25,
) -> List[dict]:
    """Demote synthetic-only candidates (enveda-180 / pluskal_ms2 / drug_plus only) to tail of top-25."""
    if len(items) < 2 or not synth_keys:
        return list(items)
    lock_n = 1 if (keep1 or lib_max >= lib_lock_tau) else 0
    top = list(items[:max_cand])
    head = top[:lock_n]
    kept = [it for it in top[lock_n:] if it["key"] not in synth_keys]
    demoted = [it for it in top[lock_n:] if it["key"] in synth_keys]
    if not kept or not demoted:
        return list(items)
    return head + kept + demoted + list(items[max_cand:])


def apply_uniq_11(
    qmap: Dict[int, List[dict]],
    lib_max_by_qi: Optional[Dict[int, float]] = None,
    lib_lock_tau: float = 0.95,
) -> Dict[int, List[dict]]:
    """Resolve duplicate Rank-1 structures across queries within a panel by confidence margin."""
    out = {qi: list(its) for qi, its in qmap.items()}

    def _margin(qi: int) -> float:
        its = out[qi]
        lmax = float(lib_max_by_qi.get(qi, 0.0)) if lib_max_by_qi else 0.0
        if lmax >= lib_lock_tau:
            return 100.0 + lmax
        if len(its) >= 2:
            s0, s1 = float(its[0].get("score", 1.0)), float(its[1].get("score", 0.0))
            return max(1e-6, s0 - s1) + 0.1 * lmax
        return 0.0

    # Iterative greedy conflict resolution (usually 1-2 passes converge)
    for _ in range(3):
        owners: Dict[str, List[int]] = {}
        for qi, its in out.items():
            if its:
                owners.setdefault(its[0]["key"], []).append(qi)
        changed = False
        for key, qis in owners.items():
            if len(qis) <= 1:
                continue
            qis_sorted = sorted(qis, key=_margin, reverse=True)
            for loser in qis_sorted[1:]:
                lmax = float(lib_max_by_qi.get(loser, 0.0)) if lib_max_by_qi else 0.0
                if lmax >= lib_lock_tau or len(out[loser]) < 2:
                    continue
                # Swap rank 1 and rank 2 if rank 2 isn't also heavily taken
                out[loser] = [out[loser][1], out[loser][0]] + out[loser][2:]
                changed = True
        if not changed:
            break
    return out


_FORM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _parse_formula_counts(formula: str) -> Dict[str, int]:
    if not formula:
        return {}
    d: Dict[str, int] = {}
    for sym, num in _FORM_RE.findall(str(formula)):
        d[sym] = d.get(sym, 0) + (int(num) if num else 1)
    return d


def apply_element_formula_guard(
    items: List[dict],
    el_pred: np.ndarray,
    lib_max: float = 0.0,
    lib_lock_tau: float = 0.90,
    lam: float = 0.5,
    max_cand: int = 25,
) -> List[dict]:
    """Pilot: penalize candidates whose formula strongly disagrees with high-confidence FPNet element predictions.
    Note: els/elm predict [C, H, N, O, P, S, F, Cl, Br, I] (10 heteroatom/backbone counts).
    """
    if len(items) < 2 or lib_max >= lib_lock_tau or el_pred is None or len(el_pred) < 10:
        return list(items)
    # Rare heteroatoms: P(4), S(5), F(6), Cl(7), Br(8), I(9)
    rare_idx = [(4, "P"), (5, "S"), (6, "F"), (7, "Cl"), (8, "Br"), (9, "I")]
    top = list(items[:max_cand])
    pen = np.zeros(len(top), dtype=np.float64)
    has_any_form = False
    for i, it in enumerate(top):
        fc = _parse_formula_counts(it.get("formula", ""))
        if not fc:
            continue
        has_any_form = True
        for idx, sym in rare_idx:
            pred = float(el_pred[idx])
            actual = fc.get(sym, 0)
            if pred < 0.08 and actual >= 1:
                pen[i] -= 1.0
            elif pred > 1.25 and actual == 0:
                pen[i] -= 1.0
    if not has_any_form or np.all(pen == 0):
        return list(items)
    rk = -np.log(np.arange(1, len(top) + 1, dtype=np.float64))
    z_rk = (rk - rk.mean()) / (rk.std() + 1e-9)
    order = np.argsort(-(z_rk + float(lam) * pen), kind="stable")
    return [top[int(j)] for j in order] + list(items[max_cand:])
