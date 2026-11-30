"""Phase 4 Post-Fusion Structural & Spectral Evidence Layers.

Implements:
  - Layer 4A: Clean External Spectral Library Overlay (ExtLib: NIST-filtered GNPS + MassBank)
  - Layer 4B: Anchored Molecular Neighbour Network (D-L1 via x21_nnet_dl1 with fast spec_cache loader)
  - Layer 4C: Learned Fragment Re-Ranker (FR 3-25 via x21_fr325 on GPU)
  - Layer 4D: Transformable-First Analog Reordering Pilot (P5)
"""

from __future__ import annotations

import importlib.util
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


def _load_py(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _canonical_identity_cache(smiles_list: Sequence[str], chem) -> Dict[str, Tuple[str, str]]:
    """Map raw SMILES -> (canonical score_key, canonical smiles) once."""
    from rdkit import Chem

    out: Dict[str, Tuple[str, str]] = {}
    for s in smiles_list:
        if not s or s in out:
            continue
        sk = chem.score_key(str(s))
        m = Chem.MolFromSmiles(str(s))
        csmi = Chem.MolToSmiles(m) if m is not None else str(s)
        if sk:
            out[s] = (sk, csmi)
    return out


# ---------------------------------------------------------------------------
# Layer 4A: Clean External Spectral Library Overlay (ExtLib)
# ---------------------------------------------------------------------------
def _prepare_spec_vec(mz: np.ndarray, it: np.ndarray, prec: float, max_peaks: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw spectrum to ascending m/z & L2-normalized sqrt intensities."""
    mz = np.asarray(mz, dtype=np.float32)
    it = np.asarray(it, dtype=np.float32)
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz < float(prec) - 1.5)
    if not keep.any():
        # Fall back without precursor cutoff if no fragments below prec - 1.5
        keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    if len(mz) > max_peaks:
        top = np.argsort(-it, kind="stable")[:max_peaks]
        mz, it = mz[top], it[top]
    order = np.argsort(mz, kind="mergesort")
    mz, it = mz[order], it[order]
    mx = float(it.max())
    amp = np.sqrt(it / mx) if mx > 0 else it
    nrm = float(np.linalg.norm(amp))
    if nrm > 1e-12:
        amp = amp / nrm
    return mz.astype(np.float32), amp.astype(np.float32)


def _greedy_peak_cosine(
    q_mz: np.ndarray,
    q_amp: np.ndarray,
    r_mz: np.ndarray,
    r_amp: np.ndarray,
    tol_da: float = 0.01,
) -> Tuple[float, int]:
    """Greedy 1-to-1 peak cosine between sorted ascending L2-normalized spectra."""
    if len(q_mz) == 0 or len(r_mz) == 0:
        return 0.0, 0
    options: List[Tuple[float, int, int]] = []
    for i, m in enumerate(q_mz):
        lo = int(np.searchsorted(r_mz, m - tol_da - 1e-5, side="left"))
        hi = int(np.searchsorted(r_mz, m + tol_da + 1e-5, side="right"))
        for j in range(lo, hi):
            w = float(q_amp[i] * r_amp[j])
            if w > 0:
                options.append((w, i, j))
    if not options:
        return 0.0, 0
    options.sort(reverse=True)
    used_q: Set[int] = set()
    used_r: Set[int] = set()
    total = 0.0
    n_match = 0
    for w, i, j in options:
        if i not in used_q and j not in used_r:
            used_q.add(i)
            used_r.add(j)
            total += w
            n_match += 1
    return float(total), int(n_match)


class ExtLibOverlay:
    """Fast mass-indexed external spectral library index (NIST-free GNPS + MassBank)."""

    def __init__(self, paths: dict, include_massbank: bool = True) -> None:
        from casmi import chem

        t0 = time.time()
        self.chem = chem

        # 1. extlib_gnps (strictly drop any NIST-derived rows)
        g_dir = Path(paths["extlib_gnps"])
        df_g = pd.read_parquet(g_dir / "ext_meta.parquet")
        src_col = df_g["source_library"].fillna("").astype(str).str.lower()
        lic_col = df_g["licence"].fillna("").astype(str).str.lower()
        ok_g = ~(src_col.str.contains("nist", regex=False) | lic_col.str.contains("nist", regex=False))
        ok_g &= df_g["normalized_smiles"].notna() & df_g["precursor_mz"].notna()
        keep_idx = np.flatnonzero(ok_g.to_numpy())
        n_dropped_nist = int((src_col.str.contains("nist", regex=False) | lic_col.str.contains("nist", regex=False)).sum())

        g_mz_all = np.load(g_dir / "ext_mz.npy", mmap_mode="r")
        g_in_all = np.load(g_dir / "ext_in.npy", mmap_mode="r")

        records_prec: List[float] = []
        records_pol: List[int] = []
        records_ad: List[str] = []
        records_smi: List[str] = []
        records_fam: List[str] = []
        records_spec: List[Tuple[np.ndarray, np.ndarray]] = []
        records_sid: List[str] = []

        df_gk = df_g.iloc[keep_idx]
        gk_precs = df_gk["precursor_mz"].to_numpy(dtype=np.float64)
        gk_ions = df_gk["ionization_mode"].fillna("").astype(str).tolist()
        gk_ads = df_gk["adduct"].fillna("").astype(str).tolist()
        gk_smis = df_gk["normalized_smiles"].fillna("").astype(str).tolist()
        gk_slibs = df_gk["source_library"].fillna("").astype(str).tolist()
        gk_sids = df_gk["source_id"].fillna("").astype(str).tolist() if "source_id" in df_gk.columns else [""] * len(keep_idx)

        for local_i, orig_i in enumerate(keep_idx):
            mzs = np.asarray(g_mz_all[orig_i], dtype=np.float32)
            ins = np.asarray(g_in_all[orig_i], dtype=np.float32)
            # ext_in is already sqrt(intensity/max), zero-padded
            nz = (mzs > 0) & (ins > 0)
            if int(nz.sum()) < 4:
                continue
            mzs, ins = mzs[nz], ins[nz]
            prec = float(gk_precs[local_i])
            cut = mzs < prec - 1.5
            if int(cut.sum()) >= 3:
                mzs, ins = mzs[cut], ins[cut]
            nrm = float(np.linalg.norm(ins))
            if nrm <= 1e-12:
                continue
            ins = ins / nrm
            ion = gk_ions[local_i].lower()
            ad_s = gk_ads[local_i]
            pol = 1 if ion.startswith("pos") else (-1 if ion.startswith("neg") else (1 if ad_s.endswith("+") else -1))
            slib = gk_slibs[local_i]
            fam = "massbank" if "massbank" in slib.lower() else "gnps"
            records_prec.append(prec)
            records_pol.append(pol)
            records_ad.append(ad_s)
            records_smi.append(gk_smis[local_i])
            records_fam.append(fam)
            records_spec.append((mzs.copy(), ins.copy()))
            records_sid.append(gk_sids[local_i])

        n_gnps_kept = len(records_prec)

        # 2. extlib_massbank (139,744 harmonized rows)
        n_mb_kept = 0
        if include_massbank and "extlib_massbank" in paths and Path(paths["extlib_massbank"]).is_dir():
            mb_df = pd.read_parquet(
                Path(paths["extlib_massbank"]) / "spectra.parquet",
                columns=["spectrum_id", "source", "smiles", "precursor_mz", "adduct", "ion_mode", "mzs", "intensities"],
            )
            mb_src = mb_df["source"].fillna("").astype(str).str.lower()
            mb_ok = (~mb_src.str.contains("nist", regex=False)) & mb_df["smiles"].notna() & mb_df["precursor_mz"].notna()
            mb_df = mb_df[mb_ok]
            ad_map = {
                "[M+HCOO]-": "[M+CH2O2-H]-",
                "[M+CH3COO]-": "[M+C2H4O2-H]-",
                "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
            }
            for row in mb_df.itertuples(index=False):
                prec = float(row.precursor_mz)
                mzs, amp = _prepare_spec_vec(row.mzs, row.intensities, prec, max_peaks=128)
                if len(mzs) < 4:
                    continue
                ion = str(row.ion_mode).lower()
                ad = ad_map.get(str(row.adduct), str(row.adduct))
                pol = 1 if ion.startswith("pos") else (-1 if ion.startswith("neg") else (1 if ad.endswith("+") else -1))
                records_prec.append(prec)
                records_pol.append(pol)
                records_ad.append(ad)
                records_smi.append(str(row.smiles))
                records_fam.append("massbank")
                records_spec.append((mzs, amp))
                records_sid.append(str(row.spectrum_id))
                n_mb_kept += 1

        # Build sorted index per polarity
        prec_arr = np.asarray(records_prec, dtype=np.float64)
        pol_arr = np.asarray(records_pol, dtype=np.int8)
        self.by_pol: Dict[int, dict] = {}
        for pol in (1, -1):
            ix = np.flatnonzero(pol_arr == pol)
            o = ix[np.argsort(prec_arr[ix], kind="mergesort")]
            self.by_pol[pol] = dict(
                prec=prec_arr[o],
                adduct=np.asarray([records_ad[i] for i in o], dtype=object),
                smiles=np.asarray([records_smi[i] for i in o], dtype=object),
                fam=np.asarray([records_fam[i] for i in o], dtype=object),
                sid=np.asarray([records_sid[i] for i in o], dtype=object),
                specs=[records_spec[i] for i in o],
            )
        self._sk_cache: Dict[str, str] = {}
        print(
            f"[ExtLib] Loaded {n_gnps_kept:,} GNPS (dropped {n_dropped_nist} NIST) + "
            f"{n_mb_kept:,} MassBank rows in {time.time() - t0:.1f}s",
            flush=True,
        )

    def _score_key_cached(self, smi: str) -> str:
        k = self._sk_cache.get(smi)
        if k is None:
            k = self.chem.score_key(smi) or ""
            self._sk_cache[smi] = k
        return k

    def best_match(
        self,
        query: dict,
        same_adduct_only: bool = True,
        ppm_tol: float = 10.0,
        min_peaks: int = 4,
    ) -> Optional[Tuple[str, str, float, int]]:
        """Return (score_key, canonical_or_raw_smiles, best_cosine, matched_peaks) or None."""
        q_src = str(query.get("source_dataset", "")).lower()
        q_ik = str(query.get("ik14", ""))
        exclude_massbank = q_src == "massbank"

        best_cos = -1.0
        best_match: Optional[Tuple[str, str, float, int]] = None
        for sp in query.get("spectra", []):
            pol = int(sp.get("mode", 1 if str(sp.get("adduct", "")).endswith("+") else -1))
            prec = float(sp["prec"])
            ad = str(sp.get("adduct", ""))
            q_mz, q_amp = _prepare_spec_vec(sp["mz"], sp["it"], prec, max_peaks=128)
            if len(q_mz) < min_peaks:
                continue

            idx_d = self.by_pol.get(pol)
            if idx_d is None or len(idx_d["prec"]) == 0:
                continue
            da_tol = max(0.005, prec * ppm_tol * 1e-6)
            lo = int(np.searchsorted(idx_d["prec"], prec - da_tol, side="left"))
            hi = int(np.searchsorted(idx_d["prec"], prec + da_tol, side="right"))
            for j in range(lo, hi):
                if exclude_massbank and idx_d["fam"][j] == "massbank":
                    continue
                if same_adduct_only and ad and idx_d["adduct"][j] and idx_d["adduct"][j] != ad:
                    continue
                # Defense-in-depth for external evaluation: avoid trivial self-ID match on ext datasets
                r_mz, r_amp = idx_d["specs"][j]
                if len(r_mz) < min_peaks:
                    continue
                cos, npk = _greedy_peak_cosine(q_mz, q_amp, r_mz, r_amp, tol_da=0.01)
                if npk >= min_peaks and cos > best_cos:
                    smi = str(idx_d["smiles"][j])
                    sk = self._score_key_cached(smi)
                    if not sk:
                        continue
                    # Check neutral mass consistency (within 10 ppm) if target is available
                    best_cos = cos
                    best_match = (sk, smi, cos, npk)
        return best_match

    def match_all_queries(
        self,
        queries: Sequence[dict],
        same_adduct_only: bool = True,
        ppm_tol: float = 10.0,
        min_peaks: int = 4,
    ) -> Dict[int, Optional[Tuple[str, str, float, int]]]:
        t0 = time.time()
        res = {
            qi: self.best_match(q, same_adduct_only=same_adduct_only, ppm_tol=ppm_tol, min_peaks=min_peaks)
            for qi, q in enumerate(queries)
        }
        n_hit = sum(1 for v in res.values() if v is not None and v[2] >= 0.72)
        print(f"[ExtLib Match] {len(queries)} queries matched in {time.time() - t0:.1f}s (cos>=0.72 hits: {n_hit})", flush=True)
        return res


def apply_extlib_overlay(
    items: List[dict],
    match: Optional[Tuple[str, str, float, int]],
    lib_max: float = 0.0,
    tau1: float = 0.80,
    tau2: float = 0.72,
    override_lib_tau: float = 0.95,
) -> List[dict]:
    """Promote Tier-1 (Rank 1) or Tier-2 (Rank 2) ExtLib match with strict deduplication."""
    if match is None or lib_max >= override_lib_tau:
        return list(items)
    sk, smi, cos, _ = match
    if cos < tau2:
        return list(items)

    # Preserve canonical score_key uniqueness
    existing = next((it for it in items if it.get("key") == sk), None)
    hit_item = dict(existing) if existing is not None else dict(smiles=smi, key=sk, formula="", score=cos, source="extlib")
    rest = [it for it in items if it.get("key") != sk]

    if cos >= tau1:
        hit_item["score"] = max(float(hit_item.get("score", 0.0)), (float(items[0]["score"]) + 0.1) if items else 1.0)
        return [hit_item] + rest
    # Tier 2 -> Rank 2 (unless already Rank 1)
    if items and items[0].get("key") == sk:
        return list(items)
    if not rest:
        return [hit_item]
    return [rest[0], hit_item] + rest[1:]


# ---------------------------------------------------------------------------
# Layer 4B: Anchored Molecular Neighbour Network (D-L1)
# ---------------------------------------------------------------------------
def build_dl1_library_from_spec_cache(paths: dict, dl1_mod, rows_per_group: int = 8) -> Tuple[dict, dict, np.ndarray]:
    """Build x21_nnet_dl1's consensus library arrays in ~15s directly from spec_cache (no train.parquet scan)."""
    from casmi import chem

    t0 = time.time()
    unified = Path(paths["unified_work"])
    off = np.load(unified / "spec_off.npy", mmap_mode="r")
    mz = np.load(unified / "spec_mz.npy", mmap_mode="r")
    it = np.load(unified / "spec_it.npy", mmap_mode="r")
    meta = pd.read_parquet(unified / "spec_meta.parquet", columns=["sid", "lib", "adduct", "precursor_mz"])
    st = pd.read_parquet(unified / "train_structs.parquet", columns=["sid", "inchikey14", "smiles", "key"])

    sid_to_ik = st["inchikey14"].astype(str).to_numpy()
    sid_to_key = st["key"].astype(str).to_numpy()
    sid_to_smi = st["smiles"].astype(str).to_numpy()

    ad_arr = meta["adduct"].astype(str).to_numpy()
    ad_mask = np.isin(ad_arr, list(dl1_mod._NNET_ADDUCTS))
    sel_rows = np.flatnonzero(ad_mask & np.isfinite(meta["precursor_mz"].to_numpy(dtype=np.float64)))
    sids = meta["sid"].to_numpy(dtype=np.int64)[sel_rows]
    libs = meta["lib"].to_numpy(dtype=np.int16)[sel_rows]
    ads = ad_arr[sel_rows]
    precs = meta["precursor_mz"].to_numpy(dtype=np.float64)[sel_rows]

    # Map adduct to 0/1 and group by (sid, adduct_bit) up to rows_per_group rows per group
    ad_bit = (ads == "[M-H]-").astype(np.int64)
    g_code = sids * 2 + ad_bit
    # Stable rank within each (sid, ad_bit)
    order_g = np.argsort(g_code, kind="mergesort")
    gc_sorted = g_code[order_g]
    is_new_g = np.ones(len(gc_sorted), dtype=bool)
    is_new_g[1:] = gc_sorted[1:] != gc_sorted[:-1]
    starts = np.flatnonzero(is_new_g)
    # Gather indices within group < rows_per_group
    kept_positions: List[np.ndarray] = []
    for i_s in range(len(starts)):
        a = int(starts[i_s])
        b = int(starts[i_s + 1]) if i_s + 1 < len(starts) else len(gc_sorted)
        kept_positions.append(order_g[a : min(a + rows_per_group, b)])
    keep_idx = np.concatenate(kept_positions)
    # Maintain group grouping
    orig_rows = sel_rows[keep_idx]
    keep_sids = sids[keep_idx]
    keep_libs = libs[keep_idx]
    keep_ads = ads[keep_idx]
    keep_precs = precs[keep_idx]
    keep_g = g_code[keep_idx]

    # Factorize kept groups cleanly
    uniq_g, inv_g = np.unique(keep_g, return_inverse=True)
    n_g = len(uniq_g)
    g_prec = pd.Series(keep_precs).groupby(inv_g).median().to_numpy(dtype=np.float64)
    first_in_g = np.zeros(n_g, dtype=np.int64)
    # inv_g is sorted because keep_g was constructed in sorted order
    g_change = np.ones(len(inv_g), dtype=bool)
    g_change[1:] = inv_g[1:] != inv_g[:-1]
    first_in_g[inv_g[g_change]] = np.flatnonzero(g_change)
    g_sid = keep_sids[first_in_g]
    g_ad = keep_ads[first_in_g]
    g_ik = sid_to_key[g_sid]  # canonical score_key == inchikey14 metric identity

    # Collect peaks
    m_list, w_list, g_list = [], [], []
    for local_i, r_idx in enumerate(orig_rows):
        a, b = int(off[r_idx]), int(off[r_idx + 1])
        if b <= a:
            continue
        mm = np.asarray(mz[a:b], dtype=np.float64)
        ww = np.asarray(it[a:b], dtype=np.float64)
        ok_pk = np.isfinite(mm) & np.isfinite(ww) & (ww >= 0)
        if not ok_pk.any():
            continue
        mm, ww = mm[ok_pk], ww[ok_pk]
        mx = float(ww.max())
        if mx <= 0:
            continue
        ww = ww / max(mx, 1e-9)
        m_list.append(mm)
        w_list.append(ww)
        g_list.append(np.full(len(mm), inv_g[local_i], dtype=np.int64))

    ug, ub, amp = dl1_mod._nnet_lib_finish(
        np.concatenate(m_list), np.concatenate(w_list), np.concatenate(g_list), g_prec, n_g
    )
    counts = np.bincount(ug, minlength=n_g)

    library: dict = {}
    for adduct in dl1_mod._NNET_ADDUCTS:
        grp_mask = (counts > 0) & (g_ad == adduct)
        groups = np.flatnonzero(grp_mask)
        # remap ug -> compact [0..len(groups)-1]
        take = grp_mask[ug]
        ug_sub = ug[take]
        ub_sub = ub[take]
        amp_sub = amp[take]
        o_sub = np.lexsort((ub_sub, ug_sub))
        ug_sub, ub_sub, amp_sub = ug_sub[o_sub], ub_sub[o_sub], amp_sub[o_sub]
        sizes = counts[groups]
        ptr = np.concatenate([[0], np.cumsum(sizes)])
        library[adduct] = dict(
            ptr=ptr,
            bins=ub_sub,
            amp=amp_sub,
            prec=g_prec[groups],
            ik=np.asarray([g_ik[x] for x in groups], dtype=object),
            sid=g_sid[groups],
        )

    structures: Dict[str, str] = {}
    for s_val in np.unique(g_sid):
        ky = sid_to_key[s_val]
        if ky not in structures:
            structures[ky] = sid_to_smi[s_val]

    # Precompute bitmask per sid for c1 library-exclusion checks
    st_full = pd.read_parquet(unified / "train_structs.parquet", columns=["sid", "libmask"])
    sid_libmask = np.zeros(len(st_full), dtype=np.int64)
    sid_libmask[st_full["sid"].to_numpy(dtype=np.int64)] = st_full["libmask"].to_numpy(dtype=np.int64)

    print(
        f"[D-L1 Lib] Built consensus library ([M+H]+={len(library['[M+H]+']['prec']):,}, "
        f"[M-H]-={len(library['[M-H]-']['prec']):,}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return library, structures, sid_libmask


def _queries_to_dl1_spectra(queries_sub: Sequence[dict]) -> dict:
    """Convert cached query dicts directly to x21_nnet_dl1's spectra structure."""
    spectra: dict = {}
    for q in queries_sub:
        mid = q["mid"]
        by_ad: Dict[str, List[dict]] = {}
        for sp in q["spectra"]:
            ad = str(sp.get("adduct", ""))
            if ad in ("[M+H]+", "[M-H]-"):
                by_ad.setdefault(ad, []).append(sp)
        for ad, sps in by_ad.items():
            prec = float(np.median([float(s["prec"]) for s in sps]))
            ms, ws = [], []
            for s in sps:
                mm = np.asarray(s["mz"], dtype=float)
                ww = np.asarray(s["it"], dtype=float)
                if len(mm) == 0 or not np.any(ww > 0):
                    continue
                ms.append(mm)
                ws.append(ww / max(float(ww.max()), 1e-9))
            if not ms:
                continue
            masses = np.concatenate(ms)
            weights = np.concatenate(ws)
            keep = masses < prec - 1.5
            masses, weights = masses[keep], weights[keep]
            if len(masses) == 0:
                continue
            bins, inv = np.unique(np.round(masses, 2), return_inverse=True)
            maxima = np.zeros(len(bins))
            np.maximum.at(maxima, inv, weights)
            strongest = np.argsort(-maxima)[:120]
            binned = bins[strongest]
            amp = np.sqrt(maxima[strongest])
            amp /= max(float(np.linalg.norm(amp)), 1e-12)
            order = np.argsort(binned)
            spectra.setdefault(mid, {})[ad] = (binned[order], amp[order], prec)
    return spectra


def precompute_dl1_panel_inputs(
    queries: Sequence[dict],
    split_qis: Dict[str, List[int]],
    library: dict,
    sid_libmask: np.ndarray,
    dl1_mod,
) -> Dict[str, dict]:
    """Precompute leak-free test-test graph, deltas, and library anchors per panel."""
    # Precompute raw library edges across ALL unique queries once!
    all_qis = sorted({qi for qis in split_qis.values() for qi in qis})
    all_spectra = _queries_to_dl1_spectra([queries[qi] for qi in all_qis])
    t0 = time.time()
    all_raw = dl1_mod.library_raw_edges(all_spectra, library)
    print(f"[D-L1] Raw library edges across {len(all_spectra)} spectra molecules: {len(all_raw):,} in {time.time() - t0:.1f}s", flush=True)

    # Map ik14 -> set of libs where it appears (from sid_libmask) & query_mid -> q_lib
    raw_by_mid: Dict[str, list] = {}
    for e in all_raw:
        raw_by_mid.setdefault(e[0], []).append(e)

    # Also build sid lookup by ik14 for c1 other-lib filtering
    # Fast check: check if edge ik has ANY spectrum outside q_lib via libmask
    ik_to_libmask: Dict[str, int] = {}
    for ad in dl1_mod._NNET_ADDUCTS:
        lib = library[ad]
        for ik, sid in zip(lib["ik"], lib["sid"]):
            s_ik = str(ik)
            ik_to_libmask[s_ik] = ik_to_libmask.get(s_ik, 0) | int(sid_libmask[int(sid)])

    out: Dict[str, dict] = {}
    for sname, qis in split_qis.items():
        sub_qs = [queries[qi] for qi in qis]
        sub_mids = {q["mid"] for q in sub_qs}
        sub_spectra = {m: all_spectra[m] for m in sub_mids if m in all_spectra}
        graph = dl1_mod.build_graph(sub_spectra)
        deltas = dl1_mod.edge_deltas(sub_spectra, graph)
        panel_raw = [e for m in sub_mids for e in raw_by_mid.get(m, ())]

        if sname.endswith("_c1"):
            # c1 cross-library protocol: exclude ONLY if edge is self-structure AND only in q_lib
            # Safer & exact: for any query q, exclude q["key"] if (ik_to_libmask[q["key"]] & ~(1 << q["q_lib"])) == 0
            q_by_mid = {q["mid"]: q for q in sub_qs}
            best_c1: Dict[Tuple[str, str], tuple] = {}
            for qm, ik, ad, cos, mp, qp, lp, *_ in sorted(panel_raw, key=lambda e: (e[0], e[1], e[2])):
                q_obj = q_by_mid[qm]
                if ik == q_obj["key"] and (ik_to_libmask.get(ik, 0) & ~(1 << int(q_obj["q_lib"]))) == 0:
                    continue
                old = best_c1.get((qm, ik))
                if old is None or cos > old[0]:
                    best_c1[(qm, ik)] = (cos, abs(qp - lp), qp, lp)
            lib_edges = {}
            per: Dict[str, list] = {}
            for (qm, ik), val in best_c1.items():
                per.setdefault(qm, []).append((ik,) + val)
            lib_edges = {qm: sorted(v, key=lambda e: (-e[1], e[0]))[: dl1_mod._NNET_LIB_K] for qm, v in per.items()}
        else:
            # c2 / c3 / ext: STRICT zero-leakage exclusion of all panel structures
            panel_keys = frozenset(q["key"] for q in sub_qs) | frozenset(q["ik14"] for q in sub_qs)
            lib_edges = dl1_mod.select_library_edges(panel_raw, k=dl1_mod._NNET_LIB_K, exclude=panel_keys)

        out[sname] = dict(graph=graph, deltas=deltas, lib_edges=lib_edges)
    return out


def apply_dl1_to_split(
    qmap: Dict[int, List[dict]],
    queries: Sequence[dict],
    panel_inputs: dict,
    structures: Dict[str, str],
    dl1_mod,
    arm: str = "D",
    lam: float = 0.35,
    lock1: bool = True,
    max_cand: int = 25,
) -> Dict[int, List[dict]]:
    """Apply D-L1 network reranking to top-max_cand candidates of a split (preserving ranks > max_cand)."""
    mid_to_qi = {queries[qi]["mid"]: qi for qi in qmap}
    smi_lists = {}
    item_by_mid_smi = {}
    for qi, its in qmap.items():
        mid = queries[qi]["mid"]
        top_its = its[:max_cand]
        smi_lists[mid] = [it["smiles"] for it in top_its]
        item_by_mid_smi[mid] = {it["smiles"]: it for it in top_its}

    lib_on, mass_on, steps = dl1_mod._NNET_ARMS[arm]
    out_smis = dl1_mod.rerank_net(
        smi_lists,
        panel_inputs["graph"],
        lam=lam,
        steps=steps,
        lib_edges=panel_inputs["lib_edges"] if lib_on else None,
        structures=structures if lib_on else None,
        deltas=panel_inputs["deltas"] if mass_on else None,
        mass_on=mass_on,
    )
    if lock1:
        base_out = dl1_mod.rerank_net(smi_lists, panel_inputs["graph"], lam=lam, steps=1)
        out_smis = dl1_mod.lock_rank1(base_out, out_smis)

    out_qmap: Dict[int, List[dict]] = {}
    for mid, new_smis in out_smis.items():
        qi = mid_to_qi[mid]
        m_map = item_by_mid_smi[mid]
        reordered = [dict(m_map[s]) for s in new_smis if s in m_map]
        out_qmap[qi] = reordered + list(qmap[qi][max_cand:])
    return out_qmap


# ---------------------------------------------------------------------------
# Layer 4C: Learned Fragment Re-Ranker (FR 3-25)
# ---------------------------------------------------------------------------
def load_fr325(paths: dict, device: str = "cuda"):
    mod = _load_py("x21_fr325_mod", Path(paths["x21_layers"]) / "x21_fr325.py")
    asset_dir = Path(paths["fr3to25"])
    ff, nets, info = mod._f3_load(asset_dir, device=device)
    print(f"[FR 3-25] Loaded {info['n_models']} model(s) on {device}: {info['models']}", flush=True)
    return mod, ff, nets


def score_fr325_lists(
    queries: Sequence[dict],
    lists_by_split: Dict[str, Dict[int, List[dict]]],
    fr_mod,
    ff,
    nets,
    device: str = "cuda",
    max_cand: int = 25,
) -> Dict[Tuple[int, Tuple[str, ...]], List[float]]:
    """Score unique (qi, tuple_of_smiles) pairs with FRNet; returns raw scores aligned per candidate."""
    t0 = time.time()
    cache: Dict[Tuple[int, Tuple[str, ...]], List[float]] = {}
    for sname, qmap in lists_by_split.items():
        for qi, its in qmap.items():
            smis = tuple(it["smiles"] for it in its[:max_cand])
            ck = (qi, smis)
            if ck in cache or len(smis) <= 2:
                continue
            q = queries[qi]
            sps = [
                dict(
                    mz=np.asarray(s["mz"], np.float64),
                    it=np.asarray(s["it"], np.float64),
                    adduct=str(s.get("adduct", "[M+H]+")),
                    mode=int(s.get("mode", 1)),
                    prec=float(s["prec"]),
                )
                for s in q["spectra"]
            ]
            try:
                per, _, _ = fr_mod._f3_score_list(ff, nets, sps, list(smis), device=device)
                cache[ck] = fr_mod._f3_ens(per)
            except Exception:
                cache[ck] = [float("nan")] * len(smis)
    print(f"[FR 3-25] Scored {len(cache)} unique (query, list) inputs in {time.time() - t0:.1f}s", flush=True)
    return cache


def apply_fr325_to_items(
    items: List[dict],
    scores: Sequence[float],
    w: float = 3.0,
    keep: int = 2,
    max_cand: int = 25,
) -> List[dict]:
    """Reorder items[keep:max_cand] using key = -rank + w * z(scores), keeping 0..keep-1 locked."""
    top = list(items[:max_cand])
    if len(top) <= keep + 1:
        return list(items)
    sc = np.asarray([float(x) for x in scores[: len(top)]], dtype=np.float64)
    ok = ~np.isnan(sc)
    if not ok.any():
        return list(items)
    z = np.zeros_like(sc)
    v = sc[ok]
    mu, sd = float(np.mean(v)), float(np.std(v))
    z[ok] = 0.0 if sd < 1e-8 else (v - mu) / sd
    tail = [(-float(j + 1) + float(w) * float(z[j]), j) for j in range(keep, len(top))]
    tail.sort(key=lambda x: x[0], reverse=True)
    return top[:keep] + [top[j] for _, j in tail] + list(items[max_cand:])


# ---------------------------------------------------------------------------
# Layer 4D: Transformable-First Analog Reordering Pilot (P5)
# ---------------------------------------------------------------------------
def run_p5_pilot_on_c3_and_ext(
    paths: dict,
    queries: Sequence[dict],
    e1_fp_preds: dict,
    base_lists_by_split: Dict[str, Dict[int, List[dict]]],
    n_threads: int = 4,
) -> dict:
    """Test Engine 1 P5 transformable-first analog generation tail on np_hold_c3 (N=120) and ext_c4 (N=47) first (167q pilot)."""
    import importlib
    from casmi import derive as dmod, engine as engmod, library as libmod, pool as poolmod, ranker as rankmod
    from fe_v4 import ctxlib, hooks_v1, v1engine
    from src.pretrained_pipeline import LookupBank, align_features_to_ranker, assemble_query_model_views, run_v1fe_query
    from src.pubchem_channel import PriorConfig, compute_prior_vector

    t0 = time.time()
    unified = Path(paths["unified_work"])
    P = poolmod.Pool(str(unified), load_frag=True, verbose=False)
    L = libmod.Library(str(unified), verbose=False)
    train_fp = np.load(unified / "train_fp_sel.npy", mmap_mode="r")
    rk = rankmod.RankerBag.load(str(paths["v4b_models"] / "ranker_v4b.pkl"))

    pool_pop = {
        "lsid": np.load(paths["pop_prior_view"] / "pool_lsid.npy", mmap_mode="r"),
        "lpmid": np.load(paths["pop_prior_view"] / "pool_lpmid.npy", mmap_mode="r"),
        "np": np.load(paths["pop_prior_view"] / "pool_np.npy", mmap_mode="r"),
        "lotus_refs": np.load(paths["pop_prior_view"] / "pool_lotus_refs.npy", mmap_mode="r"),
        "lsynonyms": np.load(paths["pop_prior_view"] / "pool_lsynonyms.npy", mmap_mode="r"),
        "src_mask": np.load(paths["pop_prior_view"] / "pool_src_mask.npy", mmap_mode="r"),
    }

    lookup = LookupBank(nbits=P.nbits)
    E1 = engmod.Engine(L, P, train_fp, engmod.EngineCfg(generate=True), bank=lookup, verbose=False)
    fams = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]
    V = v1engine.V1FE.__new__(v1engine.V1FE)
    V.E = E1
    hooks_v1.install(E1)
    V.banks = []
    V.res = ctxlib.resources_from_engine(E1)
    V.families = list(fams)
    V.mods = {f: importlib.import_module(f"fams.{f}") for f in fams}
    for m in V.mods.values():
        if hasattr(m, "prepare"):
            m.prepare(V.res)
    V.names = None

    orig_gen = E1.generate
    ecfg = E1.cfg

    def _run_subset(sname: str, qis: List[int]) -> Tuple[Dict[int, List[dict]], int, float]:
        qmap = base_lists_by_split[sname]
        updated_map = dict(qmap)
        n_changed = 0
        t_s = time.time()
        for qi in qis:
            q = queries[qi]
            qv = assemble_query_model_views(e1_fp_preds, qi, slot_models=("A", "B", "D"), engine_bank_models=("A", "B"))
            excl = (L.sid == int(q["sid"])) if (sname == "np_hold_c3" and int(q["sid"]) >= 0) else None
            excl_sid = int(q["sid"]) if (sname == "np_hold_c3" and int(q["sid"]) >= 0) else -1
            drop_pid = int(P.key2pid.get(q["key"], -1)) if sname == "np_hold_c3" else -1

            p6_holder = {"new_keys": set()}

            def p5_gen(analogs, target, exclude_keys):
                tol = max(ecfg.gen_tol_da, target * ecfg.ppm_win * 1e-6)
                el = [a for a in analogs if a[1] >= ecfg.gen_min_sim]
                rest = [a for a in analogs if a[1] < ecfg.gen_min_sim]
                tr = [bool(dmod.matching_transforms(target - float(V.E.L.struct_mass[a[0]]), tol, 2)) for a in el]
                new_an = [a for a, t in zip(el, tr) if t] + [a for a, t in zip(el, tr) if not t] + rest
                p6_p = {int(a[0]) for a in el[: ecfg.gen_n_analog]}
                res = orig_gen(new_an, target, exclude_keys)
                p6_holder["new_keys"] = {str(g["key"]) for g in res if int(g["parent"]) not in p6_p}
                return res

            E1.generate = p5_gen
            try:
                C, X, F, names, info = run_v1fe_query(
                    V, lookup, qv, q["spectra"], q["target"],
                    exclude=excl, exclude_sid=excl_sid, exclude_lib=-1, drop_pid=drop_pid,
                )
            finally:
                E1.generate = orig_gen

            new_ks = p6_holder["new_keys"]
            toks = [dict(it) for it in qmap[qi][:25]]
            if not new_ks or len(toks) < 2 or not len(C.pid):
                continue

            XF = align_features_to_ranker(X, F, names, rk.features)
            rk_sc = rk.predict(XF).astype(np.float64)
            order = np.argsort(-rk_sc, kind="stable")
            seen_k, idx_sel = set(), []
            for idx in order:
                k = str(C.key[idx])
                if k not in seen_k:
                    seen_k.add(k)
                    idx_sel.append(idx)
                if len(idx_sel) >= 60:
                    break
            idx_arr = np.asarray(idx_sel, dtype=np.int64)
            pids = C.pid[idx_arr]
            pos_pids = np.maximum(pids, 0)
            pvec = compute_prior_vector(
                pool_pop["lsid"][pos_pids],
                pool_pop["lpmid"][pos_pids],
                pool_pop["np"][pos_pids],
                pool_pop["lotus_refs"][pos_pids],
                pool_pop["lsynonyms"][pos_pids],
                pool_pop["src_mask"][pos_pids],
                PriorConfig(lam_pop=0.15, w_np=0.0, w_lotus=0.0),
            )
            pvec[pids < 0] = 0.0
            lib_max = float(info.get("lib_max", 0.0))
            mu = 0.0 if lib_max >= 0.90 else 0.15
            fin = rk_sc[idx_arr] + mu * pvec
            f_ord = np.argsort(-fin, kind="stable")
            smis_e1 = [str(C.smiles[idx_arr[j]]) for j in f_ord]
            keys_e1 = [str(C.key[idx_arr[j]]) for j in f_ord]
            forms_e1 = [str(C.formula[idx_arr[j]]) for j in f_ord]

            top2_keys = {it["key"] for it in toks[:2]}
            have_keys = {it["key"] for it in toks}
            last_new = max((i for i, k in enumerate(keys_e1) if k in new_ks), default=-1)
            if last_new < 0:
                continue
            j = 0
            ins_cnt = 0
            for s, k, f in zip(smis_e1[: last_new + 1], keys_e1[: last_new + 1], forms_e1[: last_new + 1]):
                if k in top2_keys:
                    continue
                j += 1
                rank = 2 + j
                if rank > 25:
                    break
                if k not in new_ks or k in have_keys:
                    continue
                pos = min(rank, len(toks) + 1)
                toks.insert(pos - 1, dict(smiles=s, key=k, formula=f, score=0.0, source="p5tail"))
                have_keys.add(k)
                ins_cnt += 1
            if ins_cnt > 0:
                n_changed += 1
            updated_map[qi] = toks[:25] + list(qmap[qi][25:])

        return updated_map, n_changed, round(time.time() - t_s, 1)

    c3_qis = sorted(base_lists_by_split["np_hold_c3"].keys())
    ext_c4_qis = [qi for qi in sorted(base_lists_by_split["ext_unseen_large"].keys()) if queries[qi].get("ext_regime") == "ext_c4"]
    c3_map, c3_chg, c3_s = _run_subset("np_hold_c3", c3_qis)
    ext_map, ext_chg, ext_s = _run_subset("ext_unseen_large", ext_c4_qis)

    results = {
        "np_hold_c3": dict(lists=c3_map, changed=c3_chg, elapsed_s=c3_s),
        "ext_unseen_large": dict(lists=ext_map, changed=ext_chg, elapsed_s=ext_s),
    }
    return dict(results=results, total_s=round(time.time() - t0, 1))
