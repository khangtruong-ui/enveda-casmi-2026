"""Modular Engine 2 (prvsiyan + megayak two-ranker engine with B4+ COCONUT/ChEBI/LMSD/PubChemLite pool).

Features:
  - Loads directly from spec_cache (spec_off, spec_mz, spec_it, spec_meta, train_structs)
  - Supports strict identity/library masking (c1: exclude_lib, c2: exclude_sid, c3: drop_keys)
  - Builds B4+ candidate pool (COCONUT + ChEBI/LMSD + PubChemLite CC0 + Train) with lazy 4-CPU Train-FP
  - Batched dual-GPU FPNet inference for both prvsiyan (fp_single_s2 + fp_merged_m1) and megayak (ours_16k + ours_26k)
  - Fits & caches 8-seed pv ranker (31 feats) + 6-seed ours ranker (39 feats, use_fp=True)
"""

from __future__ import annotations

import importlib.util
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool as MPool
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_e2_modules(npx_dir: Path):
    pv = _load_mod("eng_pv_mod", npx_dir / "eng_pv.py")
    pv_fp = _load_mod("eng_pv_fp_mod", npx_dir / "eng_pv_fp.py")
    return pv, pv_fp


# ---------------------------------------------------------------------------
# Lazy 6,930-bit RDKit Fingerprinter (exact parity with COCONUT/Bio/PubChemLite)
# ---------------------------------------------------------------------------
_FP_G: Dict[str, object] = {}


def _init_fp_worker(bits: np.ndarray) -> None:
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _FP_G["bits"] = bits
    _FP_G["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _FP_G["m3"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _FP_G["rk"] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)


def _fp_worker(smi: str) -> Optional[np.ndarray]:
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys

    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    try:
        fp = np.concatenate(
            [
                _FP_G["m2"].GetFingerprintAsNumPy(m).astype(np.uint8),
                _FP_G["m3"].GetFingerprintAsNumPy(m).astype(np.uint8),
                _FP_G["rk"].GetFingerprintAsNumPy(m).astype(np.uint8),
                np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8),
            ]
        )[_FP_G["bits"]]
        return np.packbits(fp)
    except Exception:
        return None


def _frag_worker(smi: str) -> np.ndarray:
    return _FP_G["pv_frag"](smi)


def _init_frag_worker(npx_dir_str: str) -> None:
    pv = _load_mod("eng_pv_worker", Path(npx_dir_str) / "eng_pv.py")
    _FP_G["pv_frag"] = pv.frag_masses_safe


# ---------------------------------------------------------------------------
# Library + B4+ Pool Loader
# ---------------------------------------------------------------------------
def load_e2_library(unified_work: Path) -> Tuple[dict, pd.DataFrame]:
    t0 = time.time()
    off = np.load(unified_work / "spec_off.npy")
    mz = np.load(unified_work / "spec_mz.npy")
    it = np.load(unified_work / "spec_it.npy")
    meta = pd.read_parquet(unified_work / "spec_meta.parquet")
    st = pd.read_parquet(unified_work / "train_structs.parquet")

    L = dict(
        off=off.astype(np.int64),
        mz=mz.astype(np.float32),
        it=it.astype(np.float32),
        prec=meta["precursor_mz"].to_numpy(dtype=np.float64),
        nm=meta["nm"].to_numpy(dtype=np.float64),
        pol=meta["mode"].to_numpy(dtype=np.int8),
        tims=(meta["instr"].to_numpy(dtype=np.int8) == 0),
        sid=meta["sid"].to_numpy(dtype=np.int64),
        lib=meta["lib"].to_numpy(dtype=np.int16),
        n_clean=meta["n_clean"].to_numpy(dtype=np.int32),
    )
    print(f"[E2 Library] Loaded {len(L['prec']):,} spectra, {len(st):,} train_structs in {time.time() - t0:.1f}s", flush=True)
    return L, st


def build_e2_pool(paths: dict, st: pd.DataFrame) -> dict:
    """Build B4+ pool (COCONUT + Bio + PubChemLite + Train) with lazy FP storage for Train-only rows."""
    t0 = time.time()
    coco_dir = paths["coconut_candidates"]
    bits = np.load(coco_dir / "fp_bits.npy")
    cm = pickle.load(open(coco_dir / "coco_meta.pkl", "rb"))
    co_fp = np.load(coco_dir / "coco_fp.npy")
    co_mass = np.load(coco_dir / "coco_mass.npy")
    co_keys = np.asarray(cm["keys"], dtype=object)
    co_smi = np.asarray(cm["smiles"], dtype=object)
    co_src = np.zeros(len(co_keys), dtype=np.uint8)  # 0 = COCONUT
    seen: Set[str] = set(str(k) for k in co_keys)

    # Bio (ChEBI + LIPID MAPS)
    bm = pickle.load(open(paths["bio_structures"] / "bio_meta.pkl", "rb"))
    bkeys = np.asarray(bm["keys"], dtype=object)
    bnew = np.array([str(k) not in seen for k in bkeys], dtype=bool)
    seen.update(str(k) for k in bkeys[bnew])
    bio_fp = np.load(paths["bio_structures"] / "bio_fp.npy")[bnew]
    bio_mass = np.load(paths["bio_structures"] / "bio_mass.npy")[bnew]
    bio_keys = bkeys[bnew]
    bio_smi = np.asarray(bm["smiles"], dtype=object)[bnew]
    bio_src = np.ones(len(bio_keys), dtype=np.uint8)  # 1 = Bio

    # PubChemLite CC0
    pm = pickle.load(open(paths["pubchemlite"] / "pubchemlite_meta.pkl", "rb"))
    pckeys = np.asarray(pm["keys"], dtype=object)
    pcnew = np.array([str(k) not in seen for k in pckeys], dtype=bool)
    seen.update(str(k) for k in pckeys[pcnew])
    pcl_fp = np.load(paths["pubchemlite"] / "pubchemlite_fp.npy")[pcnew]
    pcl_mass = np.load(paths["pubchemlite"] / "pubchemlite_mass.npy")[pcnew]
    pcl_keys = pckeys[pcnew]
    pcl_smi = np.asarray(pm["smiles"], dtype=object)[pcnew]
    pcl_src = np.full(len(pcl_keys), 2, dtype=np.uint8)  # 2 = PubChemLite

    # Train-only structures (not already in COCONUT/Bio/PubChemLite by key or rawkey)
    tr_key = st["key"].astype(str).to_numpy()
    tr_raw = st["rawkey"].astype(str).to_numpy()
    tr_new = np.array([(k not in seen) and (rk not in seen) for k, rk in zip(tr_key, tr_raw)], dtype=bool)
    tr_mass = st["mass"].to_numpy(dtype=np.float64)[tr_new]
    tr_keys = st["key"].astype(object).to_numpy()[tr_new]
    tr_rawkeys = st["rawkey"].astype(object).to_numpy()[tr_new]
    tr_smi = st["smiles"].astype(object).to_numpy()[tr_new]
    tr_src = np.full(len(tr_keys), 3, dtype=np.uint8)  # 3 = Train-only

    pre_fp = np.vstack([co_fp, bio_fp, pcl_fp])  # uint8 (N_pre, 867)
    n_pre = len(pre_fp)
    mass = np.concatenate([co_mass, bio_mass, pcl_mass, tr_mass]).astype(np.float64)
    keys = np.concatenate([co_keys, bio_keys, pcl_keys, tr_keys])
    rawkeys = np.concatenate([co_keys, bio_keys, pcl_keys, tr_rawkeys])
    smis = np.concatenate([co_smi, bio_smi, pcl_smi, tr_smi])
    src = np.concatenate([co_src, bio_src, pcl_src, tr_src])

    # Track fp_row: >= 0 indexes into pre_fp; < 0 needs lazy computation into train_fp_map
    fp_row = np.concatenate([np.arange(n_pre, dtype=np.int32), np.full(len(tr_keys), -1, dtype=np.int32)])

    good = np.isfinite(mass)
    o = np.argsort(np.where(good, mass, 1e18), kind="mergesort")[: int(good.sum())]
    mass, keys, rawkeys, smis, src, fp_row = mass[o], keys[o], rawkeys[o], smis[o], src[o], fp_row[o]

    k2i: Dict[str, int] = {}
    for idx, (k, rk) in enumerate(zip(keys, rawkeys)):
        ks, rks = str(k), str(rk)
        if ks not in k2i:
            k2i[ks] = idx
        if rks not in k2i:
            k2i[rks] = idx

    # Map train_structs sid -> pool index p
    sid_to_p = np.full(len(st), -1, dtype=np.int64)
    for sid_val, k, rk in zip(st["sid"].to_numpy(), tr_key, tr_raw):
        p = k2i.get(k)
        if p is None:
            p = k2i.get(rk, -1)
        sid_to_p[int(sid_val)] = int(p)

    pool = dict(
        bits=bits,
        pre_fp=pre_fp,
        fp_row=fp_row,
        train_fps=np.zeros((len(keys), pre_fp.shape[1]), dtype=np.uint8),
        train_fp_ready=np.zeros(len(keys), dtype=bool),
        mass=mass,
        keys=keys,
        rawkeys=rawkeys,
        smiles=smis,
        src=src,
        k2i=k2i,
        sid_to_p=sid_to_p,
    )
    # Mark precomputed rows ready
    pre_mask = fp_row >= 0
    pool["train_fps"][pre_mask] = pre_fp[fp_row[pre_mask]]
    pool["train_fp_ready"][pre_mask] = True
    del pool["pre_fp"]

    print(
        f"[E2 Pool] {len(keys):,} total (COCONUT={int((src==0).sum()):,}, Bio={int((src==1).sum()):,}, "
        f"PCLite={int((src==2).sum()):,}, TrainOnly={int((src==3).sum()):,}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return pool


def ensure_e2_fps(pool: dict, indices: Sequence[int], workers: int = 4, cache_path: Optional[Path] = None) -> None:
    """Compute missing 6,930-bit FPs in parallel only for touched Train-only pool rows."""
    # Load disk cache if provided
    disk_cache: Dict[str, np.ndarray] = {}
    if cache_path is not None and cache_path.is_file():
        z = np.load(cache_path, allow_pickle=False)
        for k, fp in zip(z["keys"], z["fps"]):
            disk_cache[str(k)] = fp

    idx_arr = np.unique(np.asarray(indices, dtype=np.int64))
    need = idx_arr[~pool["train_fp_ready"][idx_arr]]
    if len(need) == 0:
        return

    still_need = []
    for p in need:
        ks = str(pool["keys"][p])
        if ks in disk_cache:
            pool["train_fps"][p] = disk_cache[ks]
            pool["train_fp_ready"][p] = True
        else:
            still_need.append(int(p))

    if still_need:
        t0 = time.time()
        smis = [str(pool["smiles"][p]) for p in still_need]
        with MPool(workers, initializer=_init_fp_worker, initargs=(pool["bits"],)) as mp:
            res = mp.map(_fp_worker, smis, chunksize=256)
        n_ok = 0
        for p, fp in zip(still_need, res):
            if fp is not None:
                pool["train_fps"][p] = fp
                pool["train_fp_ready"][p] = True
                disk_cache[str(pool["keys"][p])] = fp
                n_ok += 1
        print(f"[E2 LazyFP] Fingerprinted {n_ok}/{len(still_need)} Train-only rows in {time.time() - t0:.1f}s", flush=True)
        if cache_path is not None and disk_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            ks_arr = np.array(list(disk_cache.keys()), dtype=str)
            fps_arr = np.stack(list(disk_cache.values()), axis=0)
            np.savez(cache_path, keys=ks_arr, fps=fps_arr)


def unpack_e2_fps(pool: dict, idx: Sequence[int]) -> np.ndarray:
    arr = np.asarray(idx, dtype=np.int64)
    if len(arr) == 0:
        return np.zeros((0, 6930), dtype=np.uint8)
    return np.unpackbits(pool["train_fps"][arr], axis=1)[:, :6930]


# ---------------------------------------------------------------------------
# Index Builder & Per-Query Channel Extraction
# ---------------------------------------------------------------------------
def build_e2_index(L: dict, pool: dict, pv, build_pol_reps: bool = False) -> dict:
    t0 = time.time()
    L["row_p"] = pool["sid_to_p"][L["sid"]]
    ok = np.isfinite(L["nm"]) & (L["row_p"] >= 0)
    rows = np.where(ok)[0]
    o = np.argsort(L["nm"][rows], kind="mergesort")
    I = dict(lib_rows=rows[o], lib_nm=L["nm"][rows[o]])

    def _reps(sub_rows: np.ndarray) -> dict:
        npk = L["n_clean"][sub_rows]
        df = pd.DataFrame(
            {
                "row": sub_rows,
                "p": L["row_p"][sub_rows],
                "npk": npk,
                "tims": L["tims"][sub_rows],
            }
        )
        df = df.sort_values(["p", "tims", "npk", "row"], ascending=[True, False, False, True]).drop_duplicates("p")
        rep = df["row"].to_numpy(dtype=np.int64)
        rep_nm = L["nm"][rep]
        oo = np.argsort(rep_nm, kind="mergesort")
        rep = rep[oo]
        roff, rmz, rit = pv.clean_store(
            rep,
            L["off"],
            L["mz"],
            L["it"],
            pv.CFG.INT_FLOOR,
            pv.CFG.MAX_PEAKS,
            pv.CFG.INT_POWER,
            pv.CFG.ENT_WEIGHT,
        )
        return dict(
            rep=rep,
            rep_p=L["row_p"][rep],
            rep_sid=L["sid"][rep],
            rep_lib=L["lib"][rep],
            rep_nm=L["nm"][rep],
            roff=roff,
            rmz=rmz,
            rit=rit,
        )

    I["all"] = _reps(rows)
    if build_pol_reps:
        I["pos"] = _reps(rows[L["pol"][rows] == 1])
        I["neg"] = _reps(rows[L["pol"][rows] == -1])
    print(f"[E2 Index] Built {len(rows):,} library rows, {len(I['all']['rep']):,} reps in {time.time() - t0:.1f}s", flush=True)
    return I


def _analog_search_raw(
    R: dict,
    Q: List[Tuple[np.ndarray, np.ndarray]],
    target: float,
    pv,
    top_k: int = 100,
) -> List[Tuple[int, float, int, int]]:
    lo = int(np.searchsorted(R["rep_nm"], target - pv.CFG.ANALOG_WIN, "left"))
    hi = int(np.searchsorted(R["rep_nm"], target + pv.CFG.ANALOG_WIN, "right"))
    if hi <= lo or not Q:
        return []
    asim = np.zeros(hi - lo, dtype=np.float32)
    shift = (target - R["rep_nm"][lo:hi]).astype(np.float32)
    for qm, qp in Q:
        asim = np.maximum(
            asim,
            pv.search_shift_pre(qm, qp, lo, hi, R["roff"], R["rmz"], R["rit"], pv.CFG.MZ_TOL, shift),
        )
    pos = np.flatnonzero(asim > 0)
    if len(pos) == 0:
        return []
    df = pd.DataFrame(
        {
            "p": R["rep_p"][lo + pos],
            "s": asim[pos],
            "sid": R["rep_sid"][lo + pos],
            "lib": R["rep_lib"][lo + pos],
        }
    )
    agg = df.sort_values("s", ascending=False, kind="mergesort").drop_duplicates("p").head(top_k)
    return [
        (int(r.p), float(r.s), int(r.sid), int(r.lib))
        for r in agg.itertuples(index=False)
    ]


def _filter_raw_analogs(
    raw_ana: List[Tuple[int, float, int, int]],
    n_analog: int,
    exclude_sid: int = -1,
    exclude_lib: int = -1,
) -> List[Tuple[int, float]]:
    out: List[Tuple[int, float]] = []
    for p, s, sid, lib in raw_ana:
        if exclude_sid >= 0:
            if exclude_lib >= 0:
                if sid == exclude_sid and lib == exclude_lib:
                    continue
            elif sid == exclude_sid:
                continue
        out.append((p, s))
        if len(out) >= n_analog:
            break
    return out


def e2_molecule_channels(
    L: dict,
    I: dict,
    specs: List[Tuple[np.ndarray, np.ndarray]],
    precs: np.ndarray,
    pols: np.ndarray,
    target: float,
    pv,
    exclude_sid: int = -1,
    exclude_lib: int = -1,
    ana_cache: Optional[dict] = None,
    cache_key: Optional[str] = None,
):
    Q = [
        pv._clean(
            np.asarray(a, np.float32),
            np.asarray(b, np.float32),
            pv.CFG.INT_FLOOR,
            pv.CFG.MAX_PEAKS,
            pv.CFG.INT_POWER,
            pv.CFG.ENT_WEIGHT,
        )
        for a, b in specs
    ]
    keep = [i for i, (a, _) in enumerate(Q) if len(a)]
    Q = [Q[i] for i in keep]
    precs = np.asarray(precs)[keep]

    tol = target * pv.CFG.PPM_WIN / 1e6
    lo = int(np.searchsorted(I["lib_nm"], target - tol, "left"))
    hi = int(np.searchsorted(I["lib_nm"], target + tol, "right"))
    crow = I["lib_rows"][lo:hi]
    if exclude_sid >= 0 and len(crow):
        if exclude_lib >= 0:
            mask = ~((L["sid"][crow] == exclude_sid) & (L["lib"][crow] == exclude_lib))
        else:
            mask = L["sid"][crow] != exclude_sid
        crow = crow[mask]

    u, inv = np.unique(L["row_p"][crow], return_inverse=True)
    M = np.zeros((max(len(Q), 1), len(u)), dtype=np.float32)
    MS = np.zeros_like(M)
    for j, (qm, qp) in enumerate(Q):
        if len(crow) == 0:
            break
        s = pv.search(
            qm, qp, crow, L["off"], L["mz"], L["it"],
            pv.CFG.MZ_TOL, pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, pv.CFG.INT_POWER, pv.CFG.ENT_WEIGHT,
        )
        np.maximum.at(M[j], inv, s)
        sh = (precs[j] - L["prec"][crow]).astype(np.float32)
        s2 = pv.search_shift_rows(
            qm, qp, crow, L["off"], L["mz"], L["it"],
            pv.CFG.MZ_TOL, pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, pv.CFG.INT_POWER, pv.CFG.ENT_WEIGHT, sh,
        )
        np.maximum.at(MS[j], inv, s2)

    cnt = np.bincount(inv, minlength=len(u)).astype(np.float32)
    z = np.zeros(0, dtype=np.float32)
    lib = (u, M.max(0) if len(u) else z, M.mean(0) if len(u) else z, MS.max(0) if len(u) else z, cnt)

    if ana_cache is not None and cache_key is not None and cache_key in ana_cache:
        raw_ana = ana_cache[cache_key]
    else:
        raw_ana = _analog_search_raw(I["all"], Q, target, pv, top_k=100)
        if ana_cache is not None and cache_key is not None:
            ana_cache[cache_key] = raw_ana
    ana = _filter_raw_analogs(raw_ana, pv.CFG.N_ANALOG, exclude_sid=exclude_sid, exclude_lib=exclude_lib)
    return lib, ana, []


# ---------------------------------------------------------------------------
# Batched Dual-GPU FPNet Inference for Engine 2
# ---------------------------------------------------------------------------
@torch.no_grad()
def _run_e2_fp_pair(
    tag: str,
    single_path: Path,
    merged_path: Path,
    queries_specs: Sequence[List[dict]],
    pv_fp,
    device: str,
    batch_size: int = 128,
) -> Dict[str, List[Optional[np.ndarray]]]:
    single_nets, _, _ = pv_fp.load_fp_models([str(single_path)], device)
    _, merged_nets, _ = pv_fp.load_fp_models([str(merged_path)], device)
    net_s = single_nets[0]
    net_m = merged_nets[0]

    # Build flat batches for single & merged spectra
    s_P, s_prec, s_ad, s_ins, s_ce, s_mode, s_spans = [], [], [], [], [], [], []
    m_P, m_prec, m_ad, m_ins, m_ce, m_mode, m_idx = [], [], [], [], [], [], []

    for qi, specs in enumerate(queries_specs):
        s0 = len(s_P)
        clean_specs = []
        precs, ads, inss, ces, modes = [], [], [], [], []
        for s in specs[:16]:
            mz_a = np.asarray(s["mz"], np.float32)
            it_a = np.asarray(s["it"], np.float32)
            prec = float(s["prec"])
            keep = mz_a <= prec + 2.0
            mz_a, it_a = mz_a[keep], it_a[keep]
            mx = float(it_a.max()) if len(it_a) else 0.0
            it_a = (it_a / mx) if mx > 0 else it_a
            clean_specs.append((mz_a, it_a))
            pm, pi = pv_fp.prep_peaks(mz_a, it_a, prec)
            ad_str = str(s.get("adduct") or "<unk>")
            in_str = str(s.get("instrument") or "QTOF")
            ce_val = float(s.get("ce")) if (s.get("ce") is not None and np.isfinite(float(s.get("ce")))) else 25.0
            md_val = float(s["mode"])
            precs.append(prec)
            ads.append(ad_str)
            inss.append(in_str)
            ces.append(ce_val)
            modes.append(md_val)
            if len(pm):
                s_P.append((pm, pi))
                s_prec.append(prec)
                s_ad.append(pv_fp.ADDUCT_IX.get(ad_str, pv_fp.ADDUCT_IX["<unk>"]))
                s_ins.append(pv_fp.instr_family(in_str))
                s_ce.append(ce_val)
                s_mode.append(md_val)
        s_spans.append((s0, len(s_P)))

        if clean_specs:
            mm, mi = pv_fp.merge_peaks(clean_specs)
            pm_med = float(np.median(precs))
            mp_m, mp_i = pv_fp.prep_peaks(mm, mi, pm_med)
            if len(mp_m):
                m_P.append((mp_m, mp_i))
                m_prec.append(pm_med)
                m_ad.append(pv_fp.ADDUCT_IX.get(ads[0], pv_fp.ADDUCT_IX["<unk>"]))
                m_ins.append(pv_fp.instr_family(inss[0]))
                m_ce.append(25.0)
                m_mode.append(float(np.mean(modes)))
                m_idx.append(qi)

    def _eval_flat(net, P, prec, ad, ins, ce, mode):
        n = len(P)
        if n == 0:
            return np.zeros((0, 6930), dtype=np.float32)
        outs = []
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            sub = P[s:e]
            B = len(sub)
            N = max(len(a) for a, _ in sub)
            mz = np.zeros((B, N), np.float32)
            it = np.zeros((B, N), np.float32)
            pad = np.ones((B, N), bool)
            for i, (a, b) in enumerate(sub):
                mz[i, : len(a)] = a
                it[i, : len(b)] = b
                pad[i, : len(a)] = False
            logits = net(
                torch.as_tensor(mz, device=device),
                torch.as_tensor(it, device=device),
                torch.as_tensor(pad, device=device),
                torch.as_tensor(np.asarray(prec[s:e], np.float32), device=device),
                torch.as_tensor(np.asarray(ad[s:e], np.int64), device=device),
                torch.as_tensor(np.asarray(ins[s:e], np.int64), device=device),
                torch.as_tensor(np.asarray(ce[s:e], np.float32), device=device),
                torch.as_tensor(np.asarray(mode[s:e], np.float32), device=device),
            )
            outs.append(logits.float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    zs_flat = _eval_flat(net_s, s_P, s_prec, s_ad, s_ins, s_ce, s_mode)
    zm_flat = _eval_flat(net_m, m_P, m_prec, m_ad, m_ins, m_ce, m_mode)
    m_map = {qi: row for row, qi in enumerate(m_idx)}

    out: List[Optional[np.ndarray]] = []
    for qi, (a, b) in enumerate(s_spans):
        parts = []
        if b > a:
            parts.append(zs_flat[a:b].mean(0))
        if qi in m_map:
            parts.append(zm_flat[m_map[qi]])
        out.append(np.mean(parts, axis=0).astype(np.float32) if parts else None)

    del net_s, net_m
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {tag: out}


def batch_predict_e2_fps(
    queries_specs: Sequence[List[dict]],
    paths: dict,
    pv_fp,
    batch_size: int = 128,
) -> Dict[str, List[Optional[np.ndarray]]]:
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev0 = "cuda:0" if n_gpu >= 1 else "cpu"
    dev1 = "cuda:1" if n_gpu >= 2 else dev0

    pv_s = paths["e2_fp_models"] / "fp_single_s2.pt"
    pv_m = paths["e2_fp_models"] / "fp_merged_m1.pt"
    my_s = paths["e2_sim_rows"] / "ours_fpnet_single_16k.pt"
    my_m = paths["e2_sim_rows"] / "ours_fpnet_merged_26k.pt"

    out: Dict[str, List[Optional[np.ndarray]]] = {}
    if n_gpu >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_run_e2_fp_pair, "pv", pv_s, pv_m, queries_specs, pv_fp, dev0, batch_size)
            f1 = ex.submit(_run_e2_fp_pair, "ours", my_s, my_m, queries_specs, pv_fp, dev1, batch_size)
            out.update(f0.result())
            out.update(f1.result())
    else:
        out.update(_run_e2_fp_pair("pv", pv_s, pv_m, queries_specs, pv_fp, dev0, batch_size))
        out.update(_run_e2_fp_pair("ours", my_s, my_m, queries_specs, pv_fp, dev0, batch_size))
    return out


# ---------------------------------------------------------------------------
# Two-Ranker Bag Fit / Cache & Feature Assembly
# ---------------------------------------------------------------------------
def fit_or_load_e2_rankers(paths: dict, cache_path: Optional[Path] = None) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier

    if cache_path is not None and cache_path.is_file():
        return pickle.load(open(cache_path, "rb"))

    t0 = time.time()
    gbm_cfg = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)

    z_pv = np.load(paths["e2_rank_train"] / "rank_train.npz")
    pv_rankers = [
        HistGradientBoostingClassifier(random_state=sd, **gbm_cfg).fit(
            z_pv["X"], z_pv["Y"], sample_weight=np.where(z_pv["M"] == 0, w1, 1.0 - w1)
        )
        for w1 in (0.30, 0.60)
        for sd in (0, 1, 2, 3)
    ]
    t_pv = time.time() - t0

    t1 = time.time()
    z_my = np.load(paths["e2_sim_rows"] / "sim_rank_rows_fppair.npz", allow_pickle=True)
    my_rankers = [
        HistGradientBoostingClassifier(random_state=sd, **gbm_cfg).fit(
            z_my["X"], z_my["Y"], sample_weight=np.where(z_my["S"] == 0, wA, 1.0 - wA)
        )
        for wA in (0.35, 0.55)
        for sd in (0, 1, 2, 3, 4, 5)
    ]
    t_my = time.time() - t1

    bundle = dict(
        pv_rankers=pv_rankers,
        my_rankers=my_rankers,
        blocks=[str(b) for b in z_my["blocks"]],
        fit_pv_s=round(t_pv, 2),
        fit_ours_s=round(t_my, 2),
    )
    print(f"[E2 Rankers] Fit pv (8 GBMs, {t_pv:.1f}s) + ours (12 GBMs, {t_my:.1f}s)", flush=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(bundle, open(cache_path, "wb"))
    return bundle


def score_e2_batch(
    queries: Sequence[dict],
    L: dict,
    I: dict,
    pool: dict,
    e2_fps: Dict[str, List[Optional[np.ndarray]]],
    ranker_bundle: dict,
    pv,
    npx_dir: Path,
    regimes: Sequence[str],
    drop_keys_list: Optional[Sequence[Set[str]]] = None,
    workers: int = 4,
    lazy_fp_cache: Optional[Path] = None,
    ana_cache: Optional[dict] = None,
) -> Dict[int, dict]:
    """Run full Engine 2 channel extraction, lazy FPs, MetFrag-lite, and two-ranker scoring."""
    from casmi import chem

    t0 = time.time()
    recs = []
    touched_pool_idxs: List[np.ndarray] = []

    for qi, q in enumerate(queries):
        reg = regimes[qi]
        target = float(q["target"])
        if target <= 0 or not q["spectra"]:
            recs.append(dict(qi=qi, cand=np.zeros(0, dtype=np.int64)))
            continue

        excl_sid = -1
        excl_lib = -1
        if reg == "c1" and q.get("sid", -1) >= 0:
            excl_sid = int(q["sid"])
            excl_lib = int(q["q_lib"])
        elif reg in ("c2", "c3") and q.get("sid", -1) >= 0:
            excl_sid = int(q["sid"])

        specs_pairs = []
        precs, modes = [], []
        for s in q["spectra"][:16]:
            a_ = np.asarray(s["mz"], np.float32)
            b_ = np.asarray(s["it"], np.float32)
            k_ = a_ <= float(s["prec"]) + 2.0
            a_, b_ = a_[k_], b_[k_]
            mx = float(b_.max()) if len(b_) else 0.0
            specs_pairs.append((a_, b_ / mx if mx > 0 else b_))
            precs.append(float(s["prec"]))
            modes.append(float(s["mode"]))

        lib, ana, anapol = e2_molecule_channels(
            L, I, specs_pairs, np.asarray(precs), np.asarray(modes), target, pv,
            exclude_sid=excl_sid, exclude_lib=excl_lib,
            ana_cache=ana_cache, cache_key=q.get("mid"),
        )
        if (qi + 1) % 50 == 0 or (qi + 1) == len(queries):
            print(f"  [E2 Channels] {qi + 1}/{len(queries)} ({time.time() - t0:.1f}s)", flush=True)

        # Candidate window (+ c3 drop)
        def _win(ppm: float) -> np.ndarray:
            a = int(np.searchsorted(pool["mass"], target * (1.0 - ppm / 1e6), "left"))
            b = int(np.searchsorted(pool["mass"], target * (1.0 + ppm / 1e6), "right"))
            return np.arange(a, b, dtype=np.int64)

        cand = _win(pv.CFG.PPM_WIN)
        if len(cand) == 0:
            cand = _win(pv.CFG.PPM_FALLBACK)
        if drop_keys_list is not None and drop_keys_list[qi]:
            dk = drop_keys_list[qi]
            keep_m = np.array(
                [(str(pool["keys"][c]) not in dk) and (str(pool["rawkeys"][c]) not in dk) for c in cand],
                dtype=bool,
            )
            cand = cand[keep_m]

        u, lmax, lmean, lsh, lcnt = lib
        pos = {int(x): i for i, x in enumerate(u)}
        ci = np.array([pos.get(int(c), -1) for c in cand], dtype=np.int64)
        has = ci >= 0

        rec = dict(
            qi=qi,
            target=target,
            cand=cand,
            specs=specs_pairs,
            mode=float(np.mean(modes)),
            modes=np.asarray(modes, dtype=np.float32),
            ana=ana,
            anapol=anapol,
            zlog_pv=e2_fps["pv"][qi],
            zlog_ours=e2_fps["ours"][qi],
        )
        for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", lcnt)):
            v = np.zeros(len(cand), dtype=np.float32)
            if len(cand):
                v[has] = arr[ci[has]]
            rec[nm_] = v
        recs.append(rec)

        if len(cand):
            touched_pool_idxs.append(cand)
        if ana:
            touched_pool_idxs.append(np.array([p for p, _ in ana], dtype=np.int64))
        if anapol:
            touched_pool_idxs.append(np.array([p for p, _ in anapol], dtype=np.int64))

    if touched_pool_idxs:
        all_touched = np.unique(np.concatenate(touched_pool_idxs))
        ensure_e2_fps(pool, all_touched, workers=workers, cache_path=lazy_fp_cache)

    # MetFrag-lite across unique candidates
    non_empty_cands = [r["cand"] for r in recs if len(r["cand"])]
    if non_empty_cands:
        uc = np.unique(np.concatenate(non_empty_cands))
        t_frag = time.time()
        with MPool(workers, initializer=_init_frag_worker, initargs=(str(npx_dir),)) as mp:
            fr = mp.map(_frag_worker, [str(pool["smiles"][c]) for c in uc], chunksize=32)
        fmap = dict(zip(uc.tolist(), fr))
        print(f"[E2 MetFrag] Computed fragments for {len(uc):,} unique candidates in {time.time() - t_frag:.1f}s", flush=True)
    else:
        fmap = {}

    # Score with pv + ours rankers
    pv_rankers = ranker_bundle["pv_rankers"]
    my_rankers = ranker_bundle["my_rankers"]

    results: Dict[int, dict] = {}
    for r in recs:
        qi = r["qi"]
        cand = r["cand"]
        if len(cand) == 0:
            results[qi] = dict(smiles=[], keys=[], rawkeys=[], formulas=[], src=[], sc_pv=np.zeros(0), sc_ours=np.zeros(0), sc_blend=np.zeros(0))
            continue

        # MetFrag-lite score per candidate
        peaks = []
        for a_, b_ in r["specs"]:
            m2, i2 = pv._clean(a_, b_, pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, 1.0, False)
            peaks.append((np.asarray(m2, float), np.asarray(i2, float)))
        F1 = np.zeros((len(cand), max(len(peaks), 1)), dtype=np.float32)
        for j, c in enumerate(cand):
            fm = fmap[int(c)]
            for k, (x, y) in enumerate(peaks):
                F1[j, k] = pv.explain_score(fm, x, y, mode=r["mode"], tol=pv.CFG.MZ_TOL)
        frag = F1.max(1)

        cfp = unpack_e2_fps(pool, cand)
        ana = r["ana"]
        afp = unpack_e2_fps(pool, [p for p, _ in ana]) if ana else None
        sims = np.array([s for _, s in ana], dtype=np.float32)

        X_pv = pv.rank_features(cfp, r["lib"], afp, sims, r["zlog_pv"], frag)
        sc_pv = np.mean([m.predict_proba(X_pv)[:, 1] for m in pv_rankers], axis=0).astype(np.float64)

        X_base_ours = pv.rank_features(cfp, r["lib"], afp, sims, r["zlog_ours"], frag)
        cnt = np.log1p(r["lib_cnt"])
        lm = r["lib_mean"]
        ls = r["libsh"]
        X_libx = np.column_stack(
            [
                lm, pv._rank_norm(lm).astype(np.float32), lm - lm.max(),
                ls, pv._rank_norm(ls).astype(np.float32), ls - ls.max(),
                cnt, cnt - cnt.max(),
            ]
        ).astype(np.float32)
        X_ours = np.hstack([X_base_ours, X_libx]).astype(np.float32)
        sc_ours = np.mean([m.predict_proba(X_ours)[:, 1] for m in my_rankers], axis=0).astype(np.float64)

        assert np.isfinite(sc_pv).all() and np.isfinite(sc_ours).all(), f"NaN/Inf in E2 scores for qi={qi}"

        # Rank-blend with w_pv=0.88 (kept raw scores too so w_pv can be ablated downstream!)
        ra = 1.0 - pv._rank_norm(sc_pv)
        rb = 1.0 - pv._rank_norm(sc_ours)
        sc_blend = 0.88 * ra + 0.12 * rb + 1e-6 * sc_pv

        # Canonicalize top-80 union of pv/ours/blend to official metric key (score_key)
        top_union = np.unique(
            np.concatenate(
                [
                    np.argsort(-sc_blend, kind="mergesort")[:80],
                    np.argsort(-sc_pv, kind="mergesort")[:60],
                    np.argsort(-sc_ours, kind="mergesort")[:60],
                ]
            )
        )
        c_sub = cand[top_union]
        smis_sub = [str(pool["smiles"][c]) for c in c_sub]
        sks_sub = []
        forms_sub = []
        for c, sm in zip(c_sub, smis_sub):
            sk = chem.score_key(sm) or str(pool["keys"][c])
            p = chem.mol_props(sm)
            sks_sub.append(sk)
            forms_sub.append(p[0] if p is not None else "")

        results[qi] = dict(
            smiles=smis_sub,
            keys=sks_sub,
            rawkeys=[str(pool["rawkeys"][c]) for c in c_sub],
            formulas=forms_sub,
            src=pool["src"][c_sub].astype(np.uint8),
            sc_pv=sc_pv[top_union],
            sc_ours=sc_ours[top_union],
            sc_blend=sc_blend[top_union],
            lib_max=float(r["lib"].max()) if len(r["lib"]) else 0.0,
        )

    print(f"[E2 Batch] Scored {len(queries)} queries in {time.time() - t0:.1f}s", flush=True)
    return results
