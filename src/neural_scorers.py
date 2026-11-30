"""Phase 6 Cross-Modal Neural Scorers Ensemble & 47.7M Virtual Natural Products (VT0 + VTLP).

Implements:
  - Batched GPU CrossModalScorerBundle for scorer_v8, scorer_own, scorer_x1full, scorer_timstof
    with multiprocessed RDKit Morgan-2048 pre-fingerprinting (zero GPU starvation)
  - Score blending & 3-way RRF fusion helpers
  - Memory-mapped VT0 (47.7M Virtual NPs) + VTLP prior retriever, GPU scorer, and gated insertion
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from multiprocessing import Pool as MPool
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

_ADDUCTS_10 = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M+FA-H]-",
    "[M+H-H2O]+",
    "[M+2H]2+",
    "[M-2H]2-",
]
_ADDUCT_ALIAS = {
    "[M+CH2O2-H]-": "[M+FA-H]-",
    "[M+HCOO]-": "[M+FA-H]-",
}

_FP_MGEN = None
_FP_TAUT = None


def _init_morgan_worker() -> None:
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize

    global _FP_MGEN, _FP_TAUT
    RDLogger.DisableLog("rdApp.*")
    _FP_MGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _FP_TAUT = rdMolStandardize.TautomerEnumerator()


def _morgan_both_worker(smi: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute (morgan_notaut_packed, morgan_taut_packed) for a SMILES string."""
    from rdkit import Chem

    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        fp_no = np.packbits(_FP_MGEN.GetFingerprintAsNumPy(m).astype(np.uint8))
        m_t = _FP_TAUT.Canonicalize(m)
        fp_t = np.packbits(_FP_MGEN.GetFingerprintAsNumPy(m_t).astype(np.uint8))
        return fp_no, fp_t
    except Exception:
        return None


def _morgan_vt_fast_worker(smi: str) -> Optional[Tuple[str, np.ndarray]]:
    """Fast Morgan-2048 + raw InChIKey14 for VT0 pre-scoring (avoids slow full tautomer enumeration across 300k mols)."""
    from rdkit import Chem

    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        ik = Chem.MolToInchiKey(m)[:14]
        if not ik:
            return None
        fp = np.packbits(_FP_MGEN.GetFingerprintAsNumPy(m).astype(np.uint8))
        return ik, fp
    except Exception:
        return None


def _vt_taut_worker(s: str) -> Optional[Tuple[str, str]]:
    from rdkit import Chem

    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        mt = _FP_TAUT.Canonicalize(m)
        ik = Chem.MolToInchiKey(mt)[:14]
        return (s, ik) if ik else None
    except Exception:
        return None


def _init_vt_taut_worker() -> None:
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    global _FP_TAUT
    RDLogger.DisableLog("rdApp.*")
    params = rdMolStandardize.CleanupParameters()
    params.maxTautomers = 64
    params.maxTransforms = 128
    _FP_TAUT = rdMolStandardize.TautomerEnumerator(params)


def _vt_taut_canon_batch(smiles_list: Sequence[str], workers: int = 4) -> Dict[str, str]:
    """Compute bounded tautomer-canonical InChIKey14 in parallel ONLY for surviving top-40 VT0 hits."""
    if not smiles_list:
        return {}
    t0 = time.time()
    with MPool(workers, initializer=_init_vt_taut_worker) as mp:
        res = mp.map(_vt_taut_worker, smiles_list, chunksize=256)
    out = {item[0]: item[1] for item in res if item is not None}
    print(f"[VT0 TautCanon] Canonicalized {len(out):,}/{len(smiles_list):,} surviving SMILES in {time.time() - t0:.1f}s", flush=True)
    return out


def build_morgan_cache(smiles_list: Sequence[str], workers: int = 4) -> Tuple[List[str], Dict[str, int], np.ndarray, np.ndarray]:
    """Return (valid_smis, smi_to_idx, packed_notaut (N,256), packed_taut (N,256))."""
    uniq = sorted({s for s in smiles_list if isinstance(s, str) and s})
    t0 = time.time()
    with MPool(workers, initializer=_init_morgan_worker) as mp:
        res = mp.map(_morgan_both_worker, uniq, chunksize=512)
    valid_smis: List[str] = []
    no_list: List[np.ndarray] = []
    t_list: List[np.ndarray] = []
    for s, out in zip(uniq, res):
        if out is not None:
            valid_smis.append(s)
            no_list.append(out[0])
            t_list.append(out[1])
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}
    no_arr = np.stack(no_list, axis=0) if no_list else np.zeros((0, 256), dtype=np.uint8)
    t_arr = np.stack(t_list, axis=0) if t_list else np.zeros((0, 256), dtype=np.uint8)
    print(f"[Scorers Morgan] Precomputed {len(valid_smis):,}/{len(uniq):,} Morgan-2048 FPs in {time.time() - t0:.1f}s", flush=True)
    return valid_smis, smi_to_idx, no_arr, t_arr


def _encode_query_spectrum(s: dict, max_peaks: int = 96) -> Tuple[np.ndarray, int, np.ndarray, int]:
    mz = np.asarray(s["mz"], dtype=np.float32).reshape(-1)
    it = np.asarray(s["it"], dtype=np.float32).reshape(-1)
    prec = float(s["prec"])
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        mz = np.array([min(100.0, prec)], dtype=np.float32)
        it = np.array([1.0], dtype=np.float32)
    ix = np.argsort(-it, kind="stable")[:max_peaks]
    ix = ix[np.argsort(mz[ix], kind="stable")]
    mz, it = mz[ix], it[ix]
    it = it / max(float(it.max()), 1e-9)
    p = np.zeros((max_peaks, 4), dtype=np.float32)
    p[: len(mz)] = np.stack(
        [mz / 1000.0, np.sqrt(it), np.log1p(100.0 * it) / np.log(101.0), (prec - mz) / 1000.0],
        axis=1,
    )
    ce = s.get("ce", np.nan)
    if np.isfinite(ce):
        ev, known = float(np.clip(ce, 0.0, 500.0)) / 100.0, 1.0
    else:
        ev, known = 0.0, 0.0
    pol = float(s.get("mode", 1))
    meta = np.array([prec / 1000.0, ev, known, pol], dtype=np.float32)
    ad = _ADDUCT_ALIAS.get(str(s.get("adduct", "")), str(s.get("adduct", "")))
    ad_ix = _ADDUCTS_10.index(ad) + 1 if ad in _ADDUCTS_10 else 0
    return p, len(mz), meta, ad_ix


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class SingleNeuralScorer:
    """Wrapper handling v8, own, x1full, and timstof exact architectures and scoring formulas."""

    def __init__(self, name: str, bundle_dir: Path, model_py_path: Optional[Path] = None, device: str = "cuda:0") -> None:
        self.name = name
        self.device = device
        cfg_file = bundle_dir / "config.json" if (bundle_dir / "config.json").is_file() else bundle_dir / "config_used.json"
        self.cfg = json.loads(cfg_file.read_text())
        mpath = model_py_path or (bundle_dir / "model.py")
        mmod = _load_mod(f"nn_scorer_{name}_model", mpath)
        self.model = mmod.SpectrumCandidateModel(self.cfg).to(device)
        ckpt = torch.load(bundle_dir / "final_model.pt", map_location=device, weights_only=True)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.model.load_state_dict(sd)
        self.model.eval()
        self.is_timstof = name == "timstof"
        self.use_taut_fp = name != "v8"
        print(f"[NeuralScorer:{name}] Loaded on {device} (width={self.cfg['width']}, layers={self.cfg['layers']}, timstof={self.is_timstof})", flush=True)

    @torch.inference_mode()
    def encode_all_queries(self, queries: Sequence[dict], batch_size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
        """Encode and per-query average all query spectra on GPU."""
        all_p, all_l, all_m, all_a = [], [], [], []
        spans: List[Tuple[int, int]] = []
        max_p = int(self.cfg.get("max_peaks", 96))
        for q in queries:
            s0 = len(all_p)
            for sp in q["spectra"]:
                p, ln, mt, ad = _encode_query_spectrum(sp, max_peaks=max_p)
                all_p.append(p)
                all_l.append(ln)
                all_m.append(mt)
                all_a.append(ad)
            spans.append((s0, len(all_p)))

        p_arr = np.stack(all_p, axis=0)
        l_arr = np.asarray(all_l, dtype=np.int64)
        m_arr = np.stack(all_m, axis=0)
        a_arr = np.asarray(all_a, dtype=np.int64)

        zs_all, ps_all = [], []
        for i in range(0, len(p_arr), batch_size):
            xt = torch.as_tensor(p_arr[i : i + batch_size], device=self.device, dtype=torch.float32)
            lt = torch.as_tensor(l_arr[i : i + batch_size], device=self.device, dtype=torch.long)
            mt = torch.as_tensor(m_arr[i : i + batch_size], device=self.device, dtype=torch.float32)
            at = torch.as_tensor(a_arr[i : i + batch_size], device=self.device, dtype=torch.long)
            z, p = self.model.encode_spectra(xt, lt, mt, at)
            zs_all.append(z.cpu().numpy())
            ps_all.append(p.cpu().numpy())
        z_cat = np.concatenate(zs_all, axis=0)
        p_cat = np.concatenate(ps_all, axis=0)

        qz = np.stack([z_cat[a:b].mean(0) for a, b in spans], axis=0).astype(np.float32)
        qp = np.stack([p_cat[a:b].mean(0) for a, b in spans], axis=0).astype(np.float32)
        return qz, qp

    @staticmethod
    def build_bits_lut(device: str) -> torch.Tensor:
        return torch.tensor(
            [[(byte_val >> b) & 1 for b in range(7, -1, -1)] for byte_val in range(256)],
            dtype=torch.float32,
            device=device,
        )

    @torch.inference_mode()
    def encode_all_molecules(self, packed_fp: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """Encode precomputed Morgan-2048 fingerprints in large GPU batches using on-GPU bit unpacking."""
        if len(packed_fp) == 0:
            return np.zeros((0, self.cfg["embedding"]), dtype=np.float32)
        lut = self.build_bits_lut(self.device)
        embs = []
        for i in range(0, len(packed_fp), batch_size):
            pkt = torch.as_tensor(packed_fp[i : i + batch_size], device=self.device, dtype=torch.long)
            fp = lut[pkt].reshape(len(pkt), 2048)
            zm = self.model.encode_molecules(fp)
            embs.append(zm.cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float32)

    @torch.inference_mode()
    def score_sparse_pairs_gpu(
        self,
        qz_sub: np.ndarray,
        qp_sub: np.ndarray,
        packed_fp: np.ndarray,
        p_mol_sorted: np.ndarray,
        p_qi_sorted: np.ndarray,
        batch_size: int = 8192,
    ) -> np.ndarray:
        """Unpack Morgan FPs, encode molecules, and score sparse (mol_ix, qi_loc) pairs strictly on GPU."""
        out = np.full(len(p_mol_sorted), -np.inf, dtype=np.float32)
        if len(packed_fp) == 0 or len(p_mol_sorted) == 0:
            return out
        lut = self.build_bits_lut(self.device)
        qz_t = torch.as_tensor(qz_sub.T, device=self.device, dtype=torch.float32)  # (D, Q)
        qp_t = torch.as_tensor(qp_sub.T, device=self.device, dtype=torch.float32)  # (2048, Q)
        fp_w = float(self.cfg.get("fp_score_weight", 2.0))
        temp = float(self.cfg.get("temperature", 0.1))
        bits = float(self.cfg.get("fp_bits", 2048))

        for b0 in range(0, len(packed_fp), batch_size):
            b1 = min(b0 + batch_size, len(packed_fp))
            s0 = int(np.searchsorted(p_mol_sorted, b0, side="left"))
            s1 = int(np.searchsorted(p_mol_sorted, b1, side="left"))
            if s1 <= s0:
                continue
            pkt = torch.as_tensor(packed_fp[b0:b1], device=self.device, dtype=torch.long)
            fp_b = lut[pkt].reshape(b1 - b0, 2048)
            zm_b = self.model.encode_molecules(fp_b)
            sc_mat = zm_b @ qz_t
            if not self.is_timstof:
                sc_mat = sc_mat / temp + (fp_w / bits) * (fp_b @ qp_t)
            rm = torch.as_tensor(p_mol_sorted[s0:s1] - b0, device=self.device, dtype=torch.long)
            ql = torch.as_tensor(p_qi_sorted[s0:s1], device=self.device, dtype=torch.long)
            out[s0:s1] = sc_mat[rm, ql].cpu().numpy()
        return out

    def score_subset(
        self,
        qz: np.ndarray,
        qp: np.ndarray,
        qi: int,
        zm_sub: np.ndarray,
        fp_sub_float: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if len(zm_sub) == 0:
            return np.zeros(0, dtype=np.float32)
        cos = zm_sub @ qz[qi]
        if self.is_timstof:
            return cos.astype(np.float32)
        fp_w = float(self.cfg.get("fp_score_weight", 2.0))
        temp = float(self.cfg.get("temperature", 0.1))
        bits = float(self.cfg.get("fp_bits", 2048))
        out = cos / temp
        if fp_sub_float is not None and fp_w != 0.0:
            out = out + fp_w * (fp_sub_float @ qp[qi]) / bits
        return out.astype(np.float32)


def score_candidates_with_all_scorers(
    queries: Sequence[dict],
    lists_by_split: Dict[str, Dict[int, List[dict]]],
    paths: dict,
    workers: int = 4,
    top_n: int = 40,
) -> dict:
    """Compute and cache scores from all 4 cross-modal neural scorers across top-top_n candidates."""
    t0 = time.time()
    all_smis = sorted({it["smiles"] for qmap in lists_by_split.values() for its in qmap.values() for it in its[:top_n]})
    valid_smis, smi_to_idx, packed_notaut, packed_taut = build_morgan_cache(all_smis, workers=workers)
    n_mols = len(valid_smis)

    # Unpack float FPs only when scoring per-query slice to save RAM
    specs = {
        "v8": (Path(paths["scorer_v8"]), None, packed_notaut),
        "own": (Path(paths["scorer_own"]), None, packed_taut),
        "x1full": (Path(paths["scorer_x1full"]), Path(paths["scorer_own"]) / "model.py", packed_taut),
        "timstof": (Path(paths["scorer_timstof"]), None, packed_taut),
    }

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    unique_qis = sorted({qi for qmap in lists_by_split.values() for qi in qmap})
    # Pre-collect unique SMILES per qi
    cand_smis_by_qi: Dict[int, List[str]] = {}
    for qi in unique_qis:
        sset: Set[str] = set()
        for qmap in lists_by_split.values():
            if qi in qmap:
                sset.update(it["smiles"] for it in qmap[qi][:top_n])
        cand_smis_by_qi[qi] = sorted(s for s in sset if s in smi_to_idx)

    scores_by_model: Dict[str, Dict[int, Dict[str, float]]] = {}
    for m_name, (bdir, mpy, fp_arr) in specs.items():
        scorer = SingleNeuralScorer(m_name, bdir, model_py_path=mpy, device=dev)
        qz, qp = scorer.encode_all_queries(queries, batch_size=256)
        zm = scorer.encode_all_molecules(fp_arr, batch_size=2048)

        # Score per query using GPU matrix multiply or numpy vectorized ops
        m_scores: Dict[int, Dict[str, float]] = {}
        for qi in unique_qis:
            smis_q = cand_smis_by_qi[qi]
            if not smis_q:
                m_scores[qi] = {}
                continue
            ix = np.asarray([smi_to_idx[s] for s in smis_q], dtype=np.int64)
            fp_sub = None if scorer.is_timstof else np.unpackbits(fp_arr[ix], axis=1)[:, :2048].astype(np.float32)
            sc = scorer.score_subset(qz, qp, qi, zm[ix], fp_sub)
            m_scores[qi] = {s: float(v) for s, v in zip(smis_q, sc)}
        scores_by_model[m_name] = m_scores
        del scorer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[NeuralScorers] Scored {len(unique_qis)} queries x {n_mols:,} mols across 4 models in {time.time() - t0:.1f}s", flush=True)
    return dict(scores=scores_by_model)


def combine_neural_scorer_dicts(
    scores_by_model: Dict[str, Dict[int, Dict[str, float]]],
    weights: Dict[str, float],
    qi: int,
    smis: Sequence[str],
) -> np.ndarray:
    """Within-list standardized ensemble score across selected neural scorers."""
    tot = np.zeros(len(smis), dtype=np.float64)
    w_sum = 0.0
    for m_name, w in weights.items():
        if w == 0.0 or m_name not in scores_by_model:
            continue
        qmap = scores_by_model[m_name].get(qi, {})
        raw = np.asarray([qmap.get(s, np.nan) for s in smis], dtype=np.float64)
        ok = np.isfinite(raw)
        if ok.sum() < 2:
            continue
        v = raw[ok]
        sd = float(np.std(v))
        z = np.zeros_like(raw)
        if sd > 1e-8:
            z[ok] = (v - float(np.mean(v))) / sd
        tot += float(w) * z
        w_sum += float(w)
    return (tot / max(w_sum, 1e-9)) if w_sum > 0 else tot


# ---------------------------------------------------------------------------
# Layer 6B: 47.7M Virtual Natural Products (VT0 + VTLP)
# ---------------------------------------------------------------------------
class VT0Overlay:
    """Memory-mapped 47.7M Virtual Natural Products searcher & neural/prior scorer."""

    def __init__(self, paths: dict) -> None:
        vt0_dir = Path(paths["vt0"])
        vtlp_dir = Path(paths["vtlp"])
        self.mass = np.load(vt0_dir / "vt_mass.npy", mmap_mode="r")
        self.off = np.load(vt0_dir / "vt_off.npy", mmap_mode="r")
        self.smiles_bytes = np.load(vt0_dir / "vt_smiles.npy", mmap_mode="r")
        self.pc = np.load(vt0_dir / "vt_pc.npy", mmap_mode="r")
        self.lp_e1 = np.load(vtlp_dir / "vt_lp_e1.npy", mmap_mode="r")
        self.n_total = len(self.mass)
        print(f"[VT0] Mmap-mounted {self.n_total:,} virtual NPs + vt_lp_e1", flush=True)

    def _get_smiles(self, idx: int) -> str:
        a = int(self.off[idx])
        b = int(self.off[idx + 1])
        return bytes(self.smiles_bytes[a:b]).decode("ascii", errors="ignore")

    def retrieve_for_queries(
        self,
        queries: Sequence[dict],
        qis: Sequence[int],
        ppm_tol: float = 10.0,
        max_cand_per_query: int = 1200,
    ) -> Tuple[Dict[int, List[Tuple[int, str, float]]], Set[str]]:
        """Retrieve mass-matched VT0 candidates (prefiltered by top vt_lp_e1 if > max_cand_per_query)."""
        t0 = time.time()
        by_qi: Dict[int, List[Tuple[int, str, float]]] = {}
        uniq_smis: Set[str] = set()
        for qi in qis:
            t_mass = float(queries[qi]["target"])
            da = max(0.003, t_mass * ppm_tol * 1e-6)
            lo = int(np.searchsorted(self.mass, t_mass - da, side="left"))
            hi = int(np.searchsorted(self.mass, t_mass + da, side="right"))
            if hi <= lo:
                by_qi[qi] = []
                continue
            idxs = np.arange(lo, hi, dtype=np.int64)
            lps = np.asarray(self.lp_e1[lo:hi], dtype=np.float32)
            if len(idxs) > max_cand_per_query:
                top = np.argpartition(-lps, max_cand_per_query)[:max_cand_per_query]
                idxs = idxs[top]
                lps = lps[top]
            rows = []
            for ii, lp in zip(idxs.tolist(), lps.tolist()):
                sm = self._get_smiles(ii)
                if sm:
                    rows.append((ii, sm, float(lp)))
                    uniq_smis.add(sm)
            by_qi[qi] = rows
        n_total_hits = sum(len(v) for v in by_qi.values())
        print(
            f"[VT0 Retrieve] {len(qis)} queries -> {n_total_hits:,} pairs ({len(uniq_smis):,} unique SMILES) in {time.time() - t0:.1f}s",
            flush=True,
        )
        return by_qi, uniq_smis

    def score_vt_candidates(
        self,
        queries: Sequence[dict],
        qis: Sequence[int],
        by_qi: Dict[int, List[Tuple[int, str, float]]],
        uniq_smis: Set[str],
        paths: dict,
        scorer_weights: Dict[str, float],
        w_lp: float = 0.25,
        workers: int = 4,
        gpu_log_path: Optional[Path] = None,
    ) -> Dict[int, List[dict]]:
        """Pre-fingerprint fast on CPU, run GPU neural scoring cleanly under GPUMonitor, then tautomer-canonicalize top-25 per query."""
        from src.gpu_monitor import GPUMonitor

        t0 = time.time()
        smi_list = sorted(uniq_smis)
        with MPool(workers, initializer=_init_morgan_worker) as mp:
            res = mp.map(_morgan_vt_fast_worker, smi_list, chunksize=1024)

        valid_smis: List[str] = []
        valid_iks: List[str] = []
        fp_list: List[np.ndarray] = []
        for s, out in zip(smi_list, res):
            if out is not None:
                valid_smis.append(s)
                valid_iks.append(out[0])
                fp_list.append(out[1])
        smi_to_ix = {s: i for i, s in enumerate(valid_smis)}
        packed_fp = np.stack(fp_list, axis=0) if fp_list else np.zeros((0, 256), dtype=np.uint8)
        print(f"[VT0 Morgan Fast] Fingerprinted {len(valid_smis):,}/{len(smi_list):,} unique VT0 SMILES in {time.time() - t0:.1f}s", flush=True)

        specs = {
            "v8": (Path(paths["scorer_v8"]), None),
            "own": (Path(paths["scorer_own"]), None),
            "x1full": (Path(paths["scorer_x1full"]), Path(paths["scorer_own"]) / "model.py"),
            "timstof": (Path(paths["scorer_timstof"]), None),
        }

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        raw_model_scores: Dict[str, Dict[int, np.ndarray]] = {}
        active_models = [k for k, w in scorer_weights.items() if w > 0 and k in specs]

        # Build sparse (mol_ix, qi_loc, orig_flat_idx) table once on CPU BEFORE GPUMonitor!
        p_mol, p_qi, q_offsets = [], [], [0]
        for qi_loc, qi in enumerate(qis):
            rows = by_qi.get(qi, [])
            for _, sm, _ in rows:
                ix = smi_to_ix.get(sm, -1)
                if ix >= 0:
                    p_mol.append(ix)
                    p_qi.append(qi_loc)
            q_offsets.append(len(p_mol))
        p_mol_arr = np.asarray(p_mol, dtype=np.int64)
        p_qi_arr = np.asarray(p_qi, dtype=np.int64)
        sort_ord = np.argsort(p_mol_arr, kind="mergesort")
        p_mol_sorted = p_mol_arr[sort_ord]
        p_qi_sorted = p_qi_arr[sort_ord]
        inv_ord = np.empty_like(sort_ord)
        inv_ord[sort_ord] = np.arange(len(sort_ord), dtype=np.int64)
        qis_arr = np.asarray(qis, dtype=np.int64)

        def _run_gpu_pass() -> None:
            for m_name in active_models:
                t_m = time.time()
                bdir, mpy = specs[m_name]
                scorer = SingleNeuralScorer(m_name, bdir, model_py_path=mpy, device=dev)
                qz, qp = scorer.encode_all_queries(queries, batch_size=256)
                flat_sorted = scorer.score_sparse_pairs_gpu(
                    qz[qis_arr], qp[qis_arr], packed_fp, p_mol_sorted, p_qi_sorted, batch_size=8192
                )
                flat_orig = flat_sorted[inv_ord]
                m_dict: Dict[int, np.ndarray] = {}
                for qi_loc, qi in enumerate(qis):
                    rows = by_qi.get(qi, [])
                    arr = np.full(len(rows), -np.inf, dtype=np.float32)
                    a0, a1 = q_offsets[qi_loc], q_offsets[qi_loc + 1]
                    if a1 > a0:
                        valid_pos = [j for j, (_, sm, _) in enumerate(rows) if sm in smi_to_ix]
                        arr[valid_pos] = flat_orig[a0:a1]
                    m_dict[qi] = arr
                raw_model_scores[m_name] = m_dict
                print(f"  [VT0 GPU:{m_name}] Scored {len(p_mol_arr):,} pairs in {time.time() - t_m:.1f}s", flush=True)
                del scorer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if gpu_log_path is not None:
            with GPUMonitor(gpu_log_path, interval_sec=1):
                _run_gpu_pass()
        else:
            _run_gpu_pass()

        # Collect top-30 per query and apply exact tautomer-canonical score_key dedup once on surviving winners
        top_surviving_smis: Set[str] = set()
        pre_items_by_qi: Dict[int, Tuple[np.ndarray, List[Tuple[int, str, float]], np.ndarray]] = {}
        for qi in qis:
            rows = by_qi.get(qi, [])
            if not rows:
                continue
            lps = np.asarray([lp for _, _, lp in rows], dtype=np.float64)
            comb = float(w_lp) * lps
            for m_name in active_models:
                sc = raw_model_scores[m_name][qi].astype(np.float64)
                ok = np.isfinite(sc)
                z = np.zeros_like(sc)
                if ok.sum() >= 2:
                    v = sc[ok]
                    sd = float(np.std(v))
                    if sd > 1e-8:
                        z[ok] = (v - float(np.mean(v))) / sd
                comb += float(scorer_weights[m_name]) * z
            order = np.argsort(-comb, kind="stable")[:40]
            pre_items_by_qi[qi] = (comb, rows, order)
            for j in order:
                top_surviving_smis.add(rows[int(j)][1])

        taut_map = _vt_taut_canon_batch(sorted(top_surviving_smis), workers=workers)

        vt_cands: Dict[int, List[dict]] = {}
        for qi in qis:
            if qi not in pre_items_by_qi:
                vt_cands[qi] = []
                continue
            comb, rows, order = pre_items_by_qi[qi]
            seen_ik: Set[str] = set()
            items: List[dict] = []
            for j in order:
                _, sm, lp = rows[int(j)]
                ix = smi_to_ix.get(sm)
                if ix is None:
                    continue
                ik = taut_map.get(sm, valid_iks[ix])
                if ik in seen_ik:
                    continue
                seen_ik.add(ik)
                items.append(
                    dict(
                        smiles=sm,
                        key=ik,
                        formula="",
                        score=float(comb[int(j)]),
                        raw_scores={m_n: float(raw_model_scores[m_n][qi][int(j)]) for m_n in active_models},
                        lp=float(lp),
                        source="vt0",
                    )
                )
            vt_cands[qi] = items
        return vt_cands


def apply_vt0_overlay(
    items: List[dict],
    vt_items: Sequence[dict],
    nn_scores_by_model: Optional[Dict[str, Dict[str, float]]] = None,
    scorer_weights: Optional[Dict[str, float]] = None,
    lib_max: float = 0.0,
    lib_lock_tau: float = 0.85,
    fill_range: Tuple[int, int] = (3, 8),
    k_max: int = 10,
    c1_margin: float = 1.25,
    max_cand: int = 25,
) -> List[dict]:
    """Insert top VT0 virtual NPs into gated slots (never modifying lib_max >= lib_lock_tau)."""
    if not vt_items or lib_max >= lib_lock_tau or len(items) < 2:
        return list(items)
    cur = list(items[:max_cand])
    have = {it["key"] for it in cur}
    novel_vt = [dict(v) for v in vt_items[:k_max] if v["key"] not in have]
    if not novel_vt:
        return list(items)

    # Check gated Rank-1 promotion using apples-to-apples standardized margin on DB scale
    vt0 = novel_vt[0]
    promote_r1 = False
    if nn_scores_by_model and scorer_weights and c1_margin < 90.0:
        margins, w_tot = 0.0, 0.0
        for m_name, w in scorer_weights.items():
            if w <= 0 or m_name not in nn_scores_by_model or m_name not in vt0.get("raw_scores", {}):
                continue
            m_map = nn_scores_by_model[m_name]
            db_top = m_map.get(cur[0]["smiles"])
            db_vals = [m_map.get(it["smiles"], np.nan) for it in cur]
            db_ok = [v for v in db_vals if np.isfinite(v)]
            vt_raw = float(vt0["raw_scores"][m_name])
            if db_top is not None and len(db_ok) >= 2 and np.isfinite(vt_raw):
                sd = max(float(np.std(db_ok)), 1e-8)
                margins += float(w) * ((vt_raw - float(db_top)) / sd)
                w_tot += float(w)
        if w_tot > 0 and (margins / w_tot) > float(c1_margin):
            promote_r1 = True

    if promote_r1:
        cur = [vt0] + cur
        novel_vt = novel_vt[1:]

    # Insert remaining novel_vt into fill_range slots (1-based start..end) evenly
    lo_r, hi_r = fill_range
    slots = list(range(lo_r - 1, min(hi_r, max_cand), 1))
    out = list(cur)
    for pos_idx, v_it in zip(slots, novel_vt):
        ins_at = min(pos_idx, len(out))
        out.insert(ins_at, v_it)
    # Re-deduplicate preserving order
    seen: Set[str] = set()
    final: List[dict] = []
    for it in out:
        if it["key"] in seen:
            continue
        seen.add(it["key"])
        final.append(it)
        if len(final) >= max_cand:
            break
    return final + list(items[max_cand:])
