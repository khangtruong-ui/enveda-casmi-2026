"""Modular pretrained CASMI26 inference pipeline: batched multi-GPU FP models, V1FE + ranker_v4b,
cross-modal SpecMol rerankers, and parallel dual-GPU GLACIER + ICEBERG simulators.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


def load_asset_paths(repo_root: Optional[Path] = None) -> Dict[str, Path]:
    """Load local asset paths from work/asset_paths.json (local dev) or /kaggle/input (Kaggle)."""
    root = repo_root or Path(__file__).resolve().parent.parent
    manifest = root / "work" / "asset_paths.json"
    if manifest.is_file():
        raw = json.loads(manifest.read_text())
        return {k: Path(v) for k, v in raw.items()}
    raise FileNotFoundError(f"Asset manifest not found at {manifest}. Run src/fetch_pretrained_assets.py first.")


def setup_v4b_imports(v4b_dir: Path) -> None:
    """Ensure casmi (v4b/v6) and fe_v4 packages resolve cleanly on sys.path."""
    code_dir = str((v4b_dir / "code").resolve())
    fe_dir = str((v4b_dir / "code" / "fe_v4").resolve())
    for p in (fe_dir, code_dir):
        if p not in sys.path:
            sys.path.insert(0, p)


def clean_query_spectra(spectra: List[dict], max_spectra: int = 16) -> List[dict]:
    """Clean raw spectra identically to Engine / Resources.prepare (floor=0.001, topk=512, over=2.0)."""
    from casmi.spectra import clean_peaks

    out = []
    for s in spectra[:max_spectra]:
        m, v = clean_peaks(
            np.asarray(s["mz"], np.float64),
            np.asarray(s["it"], np.float64),
            float(s["prec"]),
            0.001,
            512,
            2.0,
        )
        d = dict(s)
        d["mz"] = m
        d["it"] = v
        out.append(d)
    return out


def build_v6_items_for_queries(
    queries_spectra: Sequence[List[dict]],
    max_spectra: int = 16,
) -> Tuple[List[dict], List[dict], List[Tuple[int, int]], List[Tuple[int, int]], List[np.ndarray]]:
    """Build flat single-spectrum and polarity-merged item lists across all queries for batched GPU inference."""
    from fe_v4 import v1engine

    all_s: List[dict] = []
    all_m: List[dict] = []
    s_spans: List[Tuple[int, int]] = []
    m_spans: List[Tuple[int, int]] = []
    m_modes_list: List[np.ndarray] = []

    for raw_specs in queries_spectra:
        prep = clean_query_spectra(raw_specs, max_spectra=max_spectra)
        items_s, items_m = v1engine.v6_items(prep)
        s0 = len(all_s)
        all_s.extend(items_s)
        s_spans.append((s0, len(all_s)))

        m0 = len(all_m)
        all_m.extend(items_m)
        m_spans.append((m0, len(all_m)))
        m_modes_list.append(np.array([it["mode"] for it in items_m], dtype=np.float32))

    return all_s, all_m, s_spans, m_spans, m_modes_list


def _run_model_on_device(
    model_path: str,
    items_s: List[dict],
    items_m: List[dict],
    device: str,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from casmi import fpnet6

    bank = fpnet6.ModelBank([model_path], device=device)
    zs, els = bank.logits_el(items_s, bs=batch_size)
    zm, elm = bank.logits_el(items_m, bs=batch_size)
    del bank
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return zs.astype(np.float32), els.astype(np.float32), zm.astype(np.float32), elm.astype(np.float32)


def batch_predict_fp_models(
    queries_spectra: Sequence[List[dict]],
    model_paths: Dict[str, Path],
    batch_size: int = 128,
    devices: Optional[List[str]] = None,
    max_spectra: int = 16,
) -> dict:
    """Run all spectrum->FP models in large GPU batches, optionally across 2 GPUs concurrently."""
    t0 = time.time()
    all_s, all_m, s_spans, m_spans, m_modes_list = build_v6_items_for_queries(
        queries_spectra, max_spectra=max_spectra
    )
    if devices is None:
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        devices = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu > 0 else ["cpu"]

    names = list(model_paths.keys())
    results: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    if len(devices) >= 2 and len(names) >= 2:
        # Balance DreamsFP models and FPNet models across GPUs
        buckets: List[List[Tuple[str, Path]]] = [[], []]
        for idx, name in enumerate(names):
            buckets[idx % 2].append((name, model_paths[name]))

        def _worker(dev: str, pairs: List[Tuple[str, Path]]):
            out = {}
            for nm, p in pairs:
                out[nm] = _run_model_on_device(str(p), all_s, all_m, dev, batch_size=batch_size)
            return out

        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_worker, devices[g], buckets[g]) for g in range(2)]
            for fut in futs:
                results.update(fut.result())
    else:
        dev = devices[0]
        for nm in names:
            results[nm] = _run_model_on_device(str(model_paths[nm]), all_s, all_m, dev, batch_size=batch_size)

    return dict(
        model_names=names,
        per_model=results,
        s_spans=s_spans,
        m_spans=m_spans,
        m_modes=m_modes_list,
        n_items_s=len(all_s),
        n_items_m=len(all_m),
        elapsed_s=round(time.time() - t0, 2),
    )


class LookupBank:
    """Drop-in replacement for casmi.fpnet.ModelBank that returns precomputed GPU logits in O(1)."""

    def __init__(self, nbits: int = 10226) -> None:
        self.nbits = nbits
        self._zs: Optional[np.ndarray] = None
        self._els: Optional[np.ndarray] = None
        self._zm: Optional[np.ndarray] = None
        self._elm: Optional[np.ndarray] = None
        self._call_idx: int = 0

    def set_query(
        self,
        zs: np.ndarray,
        els: np.ndarray,
        zm: np.ndarray,
        elm: np.ndarray,
    ) -> None:
        self._zs = zs
        self._els = els
        self._zm = zm
        self._elm = elm
        self._call_idx = 0

    def logits_el(self, items: Sequence[dict], bs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        if not items:
            self._call_idx += 1
            return np.zeros((0, self.nbits), np.float32), np.zeros((0, 10), np.float32)
        idx = self._call_idx
        self._call_idx += 1
        if idx == 0:
            assert self._zs is not None and len(items) == len(self._zs), (
                f"LookupBank call 0 mismatch: got {len(items)}, expected s={len(self._zs) if self._zs is not None else None}"
            )
            return self._zs, self._els
        if idx == 1:
            assert self._zm is not None and len(items) == len(self._zm), (
                f"LookupBank call 1 mismatch: got {len(items)}, expected m={len(self._zm) if self._zm is not None else None}"
            )
            return self._zm, self._elm
        raise RuntimeError(f"LookupBank unexpected call index {idx} (len(items)={len(items)})")


def assemble_query_model_views(
    preds: dict,
    q_idx: int,
    slot_models: Sequence[str] = ("A", "B", "D"),
    engine_bank_models: Sequence[str] = ("A", "B"),
) -> dict:
    """Slice precomputed batched predictions for query q_idx into V1FE / LookupBank structures."""
    s0, s1 = preds["s_spans"][q_idx]
    m0, m1 = preds["m_spans"][q_idx]
    modes = preds["m_modes"][q_idx]

    zs_list, els_list, zm_list, elm_list = [], [], [], []
    for nm in slot_models:
        zs, els, zm, elm = preds["per_model"][nm]
        zs_list.append(zs[s0:s1])
        els_list.append(els[s0:s1])
        zm_list.append(zm[m0:m1])
        elm_list.append(elm[m0:m1])

    eb_zs = np.mean([preds["per_model"][nm][0][s0:s1] for nm in engine_bank_models], axis=0)
    eb_els = np.mean([preds["per_model"][nm][1][s0:s1] for nm in engine_bank_models], axis=0)
    eb_zm = np.mean([preds["per_model"][nm][2][m0:m1] for nm in engine_bank_models], axis=0)
    eb_elm = np.mean([preds["per_model"][nm][3][m0:m1] for nm in engine_bank_models], axis=0)

    return dict(
        z_s=np.stack(zs_list, axis=0).astype(np.float32),
        el_s=np.stack(els_list, axis=0).astype(np.float32),
        z_m=np.stack(zm_list, axis=0).astype(np.float32),
        el_m=np.stack(elm_list, axis=0).astype(np.float32),
        m_modes=modes,
        eb_zs=eb_zs.astype(np.float32),
        eb_els=eb_els.astype(np.float32),
        eb_zm=eb_zm.astype(np.float32),
        eb_elm=eb_elm.astype(np.float32),
    )


def run_v1fe_query(
    V,
    lookup_bank: LookupBank,
    q_views: dict,
    spectra: List[dict],
    target: float,
    exclude: Optional[np.ndarray] = None,
    exclude_sid: int = -1,
    exclude_lib: int = -1,
    drop_pid: int = -1,
):
    """Run V1FE.run() using precomputed GPU logits via LookupBank (zero per-query GPU calls)."""
    from casmi.engine import FEATURES as F1
    from fe_v4 import hooks_v1

    lookup_bank.set_query(q_views["eb_zs"], q_views["eb_els"], q_views["eb_zm"], q_views["eb_elm"])

    def _patched_model_views(prep):
        return (
            q_views["z_s"],
            q_views["el_s"],
            q_views["z_m"],
            q_views["el_m"],
            q_views["m_modes"],
        )

    V.model_views = _patched_model_views
    E = V.E
    hooks_v1.reset(E)
    C, X, info = E.run(
        spectra,
        target,
        exclude=exclude,
        exclude_sid=exclude_sid,
        exclude_lib=exclude_lib,
        drop_pid=drop_pid,
    )
    if len(C.pid) == 0:
        return C, X, np.zeros((0, 0), np.float32), [], info
    rec, prep = V.context(spectra, target, C, X)
    F, names = V.features(V.view(rec, prep, target, C, X, list(F1)))
    if V.names is None:
        V.names = names
    return C, X, F, names, info


def align_features_to_ranker(
    X: np.ndarray,
    F: np.ndarray,
    f_names: Sequence[str],
    rk_features: Sequence[str],
) -> np.ndarray:
    """Assemble [X, F] and select columns in the exact order expected by ranker_v4b."""
    from casmi.engine import FEATURES as F1

    all_names = list(F1) + list(f_names)
    pos = {n: i for i, n in enumerate(all_names)}
    missing = [n for n in rk_features if n not in pos]
    if missing:
        raise KeyError(f"Missing ranker features: {missing[:10]} (total {len(missing)})")
    XF = np.concatenate([X, F], axis=1)
    idx = [pos[n] for n in rk_features]
    return np.ascontiguousarray(XF[:, idx], dtype=np.float32)


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class CrossModalScorer:
    """Batched GPU scorer for spec2mol (10,226-bit) and spec2mol-r (2,048-bit Morgan-r2)."""

    def __init__(
        self,
        repro_dir: Path,
        use_spec2mol: bool = True,
        use_spec2mol_r: bool = True,
        device: str = "cuda:0",
    ) -> None:
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.m_full = None
        self.f_full = None
        self.m_r = None
        self.f_r_spec = None
        self.f_r_fp = None

        if use_spec2mol:
            s2m_dir = repro_dir / "casmi26-spec2mol"
            mod_m = _load_py_module("s2m_model", s2m_dir / "spec2mol_model.py")
            self.f_full = _load_py_module("s2m_feat", s2m_dir / "spec2mol_features.py")
            ck = torch.load(s2m_dir / "spec2mol.pt", map_location="cpu", weights_only=False)
            cfg = dict(ck.get("cfg", {}))
            m = mod_m.SpecMol(**cfg)
            m.load_state_dict(ck["model"])
            self.m_full = m.to(self.device).eval()

        if use_spec2mol_r:
            s2mr_dir = repro_dir / "casmi26-spec2mol-r"
            mod_mr = _load_py_module("s2mr_model", s2mr_dir / "spec2mol_r_model.py")
            self.f_r_spec = _load_py_module("s2mr_spec", s2mr_dir / "spec2mol_r_spectrum.py")
            self.f_r_fp = _load_py_module("s2mr_fp", s2mr_dir / "spec2mol_r_features.py")
            ck = torch.load(s2mr_dir / "spec2mol_r.pt", map_location="cpu", weights_only=False)
            cfg = dict(ck.get("cfg", {}))
            m = mod_mr.SpecMol(**cfg)
            m.load_state_dict(ck["model"])
            self.m_r = m.to(self.device).eval()

    @torch.no_grad()
    def encode_all_queries(self, queries_spectra: Sequence[List[dict]], batch_size: int = 256) -> dict:
        """Encode all query spectra upfront on GPU, returning per-query mean embeddings and fp logits."""
        out: Dict[str, list] = {}
        if self.m_full is not None:
            peaks_l, npk_l, meta_l, add_l, spans = [], [], [], [], []
            for specs in queries_spectra:
                a = len(peaks_l)
                for s in specs[:16]:
                    pol_str = "positive" if float(s["mode"]) > 0 else "negative"
                    res = self.f_full.spectrum(s["mz"], s["it"], s["prec"], s["adduct"], pol_str, s.get("ce"))
                    if res is not None:
                        pk, k, mt, ad = res
                        peaks_l.append(pk)
                        npk_l.append(k)
                        meta_l.append(mt)
                        add_l.append(ad)
                spans.append((a, len(peaks_l)))
            if peaks_l:
                P = torch.from_numpy(np.stack(peaks_l).astype(np.float32))
                K = torch.tensor(npk_l, dtype=torch.long)
                M = torch.from_numpy(np.stack(meta_l).astype(np.float32))
                A = torch.tensor(add_l, dtype=torch.long)
                zs, lgs = [], []
                for i in range(0, len(P), batch_size):
                    z, lg = self.m_full.encode_spectra(
                        P[i : i + batch_size].to(self.device),
                        K[i : i + batch_size].to(self.device),
                        M[i : i + batch_size].to(self.device),
                        A[i : i + batch_size].to(self.device),
                    )
                    zs.append(z.cpu().numpy())
                    lgs.append(lg.cpu().numpy())
                Z = np.concatenate(zs, axis=0)
                LG = np.concatenate(lgs, axis=0)
                out["full"] = [
                    (Z[a:b].mean(0), LG[a:b].mean(0)) if b > a else None for a, b in spans
                ]
            else:
                out["full"] = [None] * len(queries_spectra)

        if self.m_r is not None:
            peaks_l, npk_l, meta_l, add_l, spans = [], [], [], [], []
            for specs in queries_spectra:
                a = len(peaks_l)
                for s in specs[:16]:
                    pol_str = "positive" if float(s["mode"]) > 0 else "negative"
                    res = self.f_r_spec.spectrum(s["mz"], s["it"], s["prec"], s["adduct"], pol_str, s.get("ce"))
                    if res is not None:
                        pk, k, mt, ad = res
                        peaks_l.append(pk)
                        npk_l.append(k)
                        meta_l.append(mt)
                        add_l.append(ad)
                spans.append((a, len(peaks_l)))
            if peaks_l:
                P = torch.from_numpy(np.stack(peaks_l).astype(np.float32))
                K = torch.tensor(npk_l, dtype=torch.long)
                M = torch.from_numpy(np.stack(meta_l).astype(np.float32))
                A = torch.tensor(add_l, dtype=torch.long)
                zs, lgs = [], []
                for i in range(0, len(P), batch_size):
                    z, lg = self.m_r.encode_spectra(
                        P[i : i + batch_size].to(self.device),
                        K[i : i + batch_size].to(self.device),
                        M[i : i + batch_size].to(self.device),
                        A[i : i + batch_size].to(self.device),
                    )
                    zs.append(z.cpu().numpy())
                    lgs.append(lg.cpu().numpy())
                Z = np.concatenate(zs, axis=0)
                LG = np.concatenate(lgs, axis=0)
                out["r"] = [
                    (Z[a:b].mean(0), LG[a:b].mean(0)) if b > a else None for a, b in spans
                ]
            else:
                out["r"] = [None] * len(queries_spectra)

        return out

    @torch.no_grad()
    def score_candidates_full(
        self,
        q_spec_repr: Optional[Tuple[np.ndarray, np.ndarray]],
        cand_smiles: Sequence[str],
        pool,
        cand_pids: Optional[Sequence[int]] = None,
        fp_weight: float = 0.0,
    ) -> np.ndarray:
        """Score candidate SMILES with spec2mol (10,226-bit)."""
        from casmi import chem

        n = len(cand_smiles)
        if self.m_full is None or q_spec_repr is None or n == 0:
            return np.zeros(n, dtype=np.float32)

        fps = np.zeros((n, pool.nbits), dtype=np.float32)
        ok = np.zeros(n, dtype=bool)
        for i, smi in enumerate(cand_smiles):
            pid = cand_pids[i] if cand_pids is not None else -1
            if pid is not None and pid >= 0:
                fps[i] = pool.fps([pid])[0]
                ok[i] = True
            else:
                rfp = chem.raw_fingerprint(str(smi))
                if rfp is not None:
                    fps[i] = rfp[pool.bits].astype(np.float32)
                    ok[i] = True

        z_mean, lg_mean = q_spec_repr
        z_t = torch.from_numpy(z_mean.astype(np.float32)).to(self.device)
        fp_t = torch.from_numpy(fps).to(self.device)
        emb = self.m_full.encode_molecules(fp_t)
        scale = float(self.m_full.scale().item())
        sc = (emb @ z_t).cpu().numpy() * scale
        if fp_weight != 0.0:
            sc = sc + fp_weight * (fps @ lg_mean) / float(pool.nbits)
        sc[~ok] = np.nan
        return sc.astype(np.float32)

    @torch.no_grad()
    def score_candidates_r(
        self,
        q_spec_repr: Optional[Tuple[np.ndarray, np.ndarray]],
        cand_smiles: Sequence[str],
    ) -> np.ndarray:
        """Score candidate SMILES with spec2mol-r (2,048-bit Morgan-r2 canonical tautomer)."""
        n = len(cand_smiles)
        if self.m_r is None or q_spec_repr is None or n == 0:
            return np.zeros(n, dtype=np.float32)

        fps = np.zeros((n, 2048), dtype=np.float32)
        ok = np.zeros(n, dtype=bool)
        for i, smi in enumerate(cand_smiles):
            v = self.f_r_fp.structure_fp(str(smi))
            if v is not None:
                fps[i] = v.astype(np.float32)
                ok[i] = True

        z_mean, lg_mean = q_spec_repr
        z_t = torch.from_numpy(z_mean.astype(np.float32)).to(self.device)
        fp_t = torch.from_numpy(fps).to(self.device)
        emb = self.m_r.encode_molecules(fp_t)
        sc = (emb @ z_t).cpu().numpy() / 0.1 + 2.0 * (fps @ lg_mean) / 2048.0
        sc[~ok] = np.nan
        return sc.astype(np.float32)


def run_simulators_parallel(
    repro_dir: Path,
    raw_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    workdir: Path,
    budget_gl_s: float = 1200.0,
    budget_ice_s: float = 1200.0,
    use_site: str = "none",
    any_rdkit: bool = True,
    wheels_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, Optional[float]]], Dict[str, Dict[str, Optional[float]]]]:
    """Run GLACIER (cuda:0) and ICEBERG (cuda:1) concurrently as isolated subprocesses."""
    ice_pkg = repro_dir / "casmi26-iceberg"
    gl_pkg = repro_dir / "casmi26-glacier"
    fuse = _load_py_module("ice_fuse", ice_pkg / "fuse.py")
    gl_fuse = _load_py_module("gl_fuse", gl_pkg / "gl_fuse.py")

    items = fuse.build_ice_input(raw_df, cands_by_mid, covered_only=True)
    workdir.mkdir(parents=True, exist_ok=True)
    extra = ["--any-rdkit"] if any_rdkit else []

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev_gl = "cuda:0" if n_gpu >= 1 else "cpu"
    dev_ice = "cuda:1" if n_gpu >= 2 else dev_gl

    # If installing cp313 rdkit wheel into a shared site dir, install once before parallel spawn
    if use_site != "none":
        site_path = Path(use_site)
        mark = site_path / ".ice_site_ok"
        if not mark.is_file():
            # Pre-seed site directory with pure-python wheels + cp313 rdkit wheel if provided
            import shutil, subprocess

            w_srcs = sorted((ice_pkg / "wheels").glob("*.whl.ice"))
            w_srcs = [w for w in w_srcs if "cp312" not in w.name]
            cp313_rdkit = repro_dir / "rdkit-wheels" / "rdkit-2025.3.6-cp313-cp313-manylinux_2_28_x86_64.whl"
            if cp313_rdkit.is_file():
                w_srcs.append(cp313_rdkit)
            tmp_w = workdir / ".tmp_wheels"
            tmp_w.mkdir(parents=True, exist_ok=True)
            copied = []
            for w in w_srcs:
                dst = tmp_w / (w.name[:-4] if w.name.endswith(".ice") else w.name)
                shutil.copyfile(w, dst)
                copied.append(str(dst))
            site_path.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile", "--target", str(site_path)] + copied,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            shutil.rmtree(tmp_w, ignore_errors=True)
            mark.write_text("preseeded\n")

    def _run_gl():
        return gl_fuse.run_gl(
            str(gl_pkg),
            items,
            workdir=str(workdir / "gl_work"),
            device=dev_gl,
            budget_s=budget_gl_s,
            site=use_site,
            wheels=str(wheels_dir) if wheels_dir else None,
            extra_args=extra,
        )

    def _run_ice():
        return fuse.run_ice(
            str(ice_pkg),
            items,
            workdir=str(workdir / "ice_work"),
            device=dev_ice,
            budget_s=budget_ice_s,
            site=use_site,
            extra_args=extra,
        )

    if n_gpu >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_gl = ex.submit(_run_gl)
            f_ice = ex.submit(_run_ice)
            return f_gl.result(), f_ice.result()
    else:
        return _run_gl(), _run_ice()


def _run_single_sim_sharded(
    sim_name: str,
    repro_dir: Path,
    raw_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    workdir: Path,
    budget_per_gpu_s: float = 1200.0,
    use_site: str = "none",
    any_rdkit: bool = True,
    wheels_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, Optional[float]]], List[dict]]:
    """Run GLACIER or ICEBERG round-robin sharded across all available CUDA GPUs."""
    ice_pkg = repro_dir / "casmi26-iceberg"
    gl_pkg = repro_dir / "casmi26-glacier"
    fuse = _load_py_module("ice_fuse", ice_pkg / "fuse.py")
    gl_fuse = _load_py_module("gl_fuse", gl_pkg / "gl_fuse.py")

    items = fuse.build_ice_input(raw_df, cands_by_mid, covered_only=True)
    workdir.mkdir(parents=True, exist_ok=True)
    extra = ["--any-rdkit"] if any_rdkit else []
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu >= 1 else ["cpu"]
    if len(devs) == 1 or len(items) < 2:
        devs = [devs[0]]
        shards = [items]
    else:
        shards = [items[i :: len(devs)] for i in range(len(devs))]

    def _run_shard(idx: int, dev: str, shard_items: list):
        sub_dir = workdir / f"{sim_name}_gpu{idx}"
        if sim_name == "glacier":
            out = gl_fuse.run_gl(
                str(gl_pkg),
                shard_items,
                workdir=str(sub_dir),
                device=dev,
                budget_s=budget_per_gpu_s,
                site=use_site,
                wheels=str(wheels_dir) if wheels_dir else None,
                extra_args=extra,
            )
            meta_p = sub_dir / "gl_out.json.meta.json"
        else:
            out = fuse.run_ice(
                str(ice_pkg),
                shard_items,
                workdir=str(sub_dir),
                device=dev,
                budget_s=budget_per_gpu_s,
                site=use_site,
                extra_args=extra,
            )
            meta_p = sub_dir / "ice_out.json.meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
        return out, meta

    merged: Dict[str, Dict[str, Optional[float]]] = {}
    metas: List[dict] = []
    if len(devs) > 1:
        with ThreadPoolExecutor(max_workers=len(devs)) as ex:
            futs = [ex.submit(_run_shard, i, d, sh) for i, (d, sh) in enumerate(zip(devs, shards)) if sh]
            for fut in futs:
                out, meta = fut.result()
                merged.update(out)
                metas.append(meta)
    else:
        out, meta = _run_shard(0, devs[0], shards[0])
        merged.update(out)
        metas.append(meta)
    return merged, metas


def run_glacier_sharded(
    repro_dir: Path,
    raw_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    workdir: Path,
    budget_per_gpu_s: float = 1200.0,
    use_site: str = "none",
    any_rdkit: bool = True,
    wheels_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, Optional[float]]], List[dict]]:
    """Run GLACIER round-robin sharded across all CUDA GPUs."""
    return _run_single_sim_sharded(
        "glacier", repro_dir, raw_df, cands_by_mid, workdir, budget_per_gpu_s, use_site, any_rdkit, wheels_dir
    )


def run_iceberg_sharded(
    repro_dir: Path,
    raw_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    workdir: Path,
    budget_per_gpu_s: float = 1200.0,
    use_site: str = "none",
    any_rdkit: bool = True,
) -> Tuple[Dict[str, Dict[str, Optional[float]]], List[dict]]:
    """Run ICEBERG round-robin sharded across all CUDA GPUs."""
    return _run_single_sim_sharded(
        "iceberg", repro_dir, raw_df, cands_by_mid, workdir, budget_per_gpu_s, use_site, any_rdkit, None
    )
