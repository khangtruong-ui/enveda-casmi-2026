"""Generate the self-contained, offline-ready Kaggle submission notebook `/root/enveda-casmi-2026/submission.ipynb`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.strip("\n").splitlines()],
    }


def _md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.strip("\n").splitlines()],
    }


CELL0_MD = r"""# Enveda CASMI 2026 — Pretrained Multi-Stage SOTA Baseline (`submission.ipynb`)

Self-contained offline Kaggle inference notebook implementing the validated 4-stage **Retrieve + Rerank + Physical Fragmentation** architecture (`A+B+D` FP Trio -> `V1FE + ranker_v4b + pool_pop` -> `PubChem 106M + Popularity Prior + Relaxed Merge` -> `Dual-GPU Sharded GLACIER + Budget-Guarded ICEBERG`).

## Validated Progression vs. Prototype v1 (`0.190` Kaggle LB)
| Benchmark Split | Prototype v1 | Pretrained v4b Baseline | **Final Promoted Pipeline** |
| :--- | :---: | :---: | :---: |
| `ext_unseen_np` (`N=69`, 100% unseen external NP) | — | `0.1422` MRR@25 | **`0.3910` MRR@25** (`2.75x`, R@1 `29.0%`, R@5 `53.6%`) |
| `c3_np` (`np_hold`, DB-dropped / simulated unseen) | — | `0.2010` MRR@25 | **`0.7307` MRR@25** (`+0.5297`) |
| `c2_np` (`np_hold`, library-blinded, in-pool) | `0.4676` | `0.9368` MRR@25 | **`0.9440–0.9572` MRR@25** |
| `e180_unseen` (`N=150`, synthetic/bio, `max_scan=3000` local) | — | `0.0022` MRR@25 | `0.0261` local / **`0.1464` full-window probe (`N=30`)** |

## Required & Optional Kaggle Datasets
Attach the competition data plus these public datasets (`internet = OFF`):
- **Required:**
  1. Competition: `enveda-CASMI26-molecule-id-mass-spectra`
  2. `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` (contains `v4b` Trio `fe_A/B/D` + `ranker_v4b.pkl`, `casmi26-v2-pool`, `casmi26-glacier`, `casmi26-iceberg`, `pubchem_tier`, and offline RDKit wheels)
  3. `dmitriigluzdov/casmi26-pubchem-popularity-prior` (contains `INDEX.json`, `fingerprint_index.py`, 106M popularity priors, and `fingerprints-*.bin` shards)
  4. `ahmedberatozer/casmi26-spec-cache` (`spec_mz.npy`, `spec_it.npy`, `spec_off.npy`, `spec_meta.parquet`, `split.parquet`)
- **Optional standalone mounts (auto-detected if attached instead of/alongside reproduction assets):**
  - `ahmedberatozer/casmi26-v4b-models`
  - `ahmedberatozer/casmi26-v2-pool`
  - `ahmedberatozer/casmi26-pubchem-tier`
"""


CELL1_PREFLIGHT = r"""# Use the Dependency Manager if needed: pip install rdkit==2026.3.3
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

T_NOTEBOOK_START = time.time()
MAX_RUNTIME_S = float(os.environ.get("CASMI_MAX_RUNTIME_S", 36000.0))  # 10h ceiling (< 12h Kaggle cap)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

IS_KAGGLE = Path("/kaggle/input").is_dir() and not os.environ.get("CASMI_LOCAL_ASSETS_JSON")
WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("./working")
ASSET_VIEW = WORK_ROOT / "_asset_view"
ASSET_VIEW.mkdir(parents=True, exist_ok=True)
OUT_SUBMISSION = WORK_ROOT / "submission.csv"

print(f"Python={sys.version.split()[0]} | PyTorch={torch.__version__} | CUDA={torch.cuda.is_available()} (n_gpu={torch.cuda.device_count()})")
for gi in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(gi)
    print(f"  GPU {gi}: {props.name} ({props.total_memory / (1024**3):.2f} GiB)")


def _symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        try:
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        except FileNotFoundError:
            pass
    os.symlink(src.resolve(), dst)


def _find_mount(*slugs: str) -> Optional[Path]:
    roots = [
        Path("/kaggle/input"),
        Path("/kaggle/input/competitions"),
        Path("/kaggle/input/datasets"),
    ]
    # Also scan /kaggle/input/datasets/<owner>/<slug>
    ds_root = Path("/kaggle/input/datasets")
    if ds_root.is_dir():
        for owner_dir in ds_root.iterdir():
            if owner_dir.is_dir():
                roots.append(owner_dir)
    for slug in slugs:
        for base in roots:
            cand = base / slug
            if cand.exists():
                return cand
    return None


def _ensure_rdkit(repro_dir: Optional[Path]) -> None:
    try:
        import rdkit  # noqa: F401
        print(f"RDKit already installed: {rdkit.__version__}")
        return
    except ImportError:
        pass
    if repro_dir is not None:
        wheel_dirs = [repro_dir / "rdkit-2026-3-3-wheel", repro_dir / "rdkit-wheels"]
        whls = []
        for wd in wheel_dirs:
            if wd.is_dir():
                whls.extend(sorted(wd.glob("*rdkit*.whl")))
        py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        matching = [w for w in whls if py_tag in w.name] or whls[:1]
        if matching:
            print(f"[deps] Installing offline RDKit wheel: {matching[0].name}")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", str(matching[0])])
            import rdkit  # noqa: F401
            print(f"RDKit installed offline: {rdkit.__version__}")
            return
    raise ImportError("rdkit is required and no offline wheel was found. Attach rdkit via Dependency Manager or repro assets.")


# 1. Resolve raw mounts (local override JSON + smoke test dir, or Kaggle /kaggle/input discovery)
local_manifest_env = os.environ.get("CASMI_LOCAL_ASSETS_JSON", "").strip()
local_paths: Dict[str, Path] = {}
if local_manifest_env and Path(local_manifest_env).is_file():
    local_paths = {k: Path(v) for k, v in json.loads(Path(local_manifest_env).read_text()).items()}

smoke_dir_env = os.environ.get("CASMI_SMOKE_TEST_DIR", "").strip()
if smoke_dir_env:
    comp_dir = Path(smoke_dir_env)
else:
    comp_dir = _find_mount("enveda-CASMI26-molecule-id-mass-spectra", "enveda-casmi26-molecule-id-mass-spectra")

repro_dir = local_paths.get("repro_assets") or _find_mount("casmi26-attributed-v4g-reproduction-assets")
_ensure_rdkit(repro_dir)

pop_prior_real = local_paths.get("pop_prior") or _find_mount("casmi26-pubchem-popularity-prior")
spec_cache_raw = local_paths.get("spec_cache") or _find_mount("casmi26-spec-cache")
v4b_raw = local_paths.get("v4b_models") or _find_mount("casmi26-v4b-models")
v2_pool_raw = local_paths.get("v2_pool") or _find_mount("casmi26-v2-pool")
pubchem_tier_raw = local_paths.get("pubchem_tier") or _find_mount("casmi26-pubchem-tier")

# 2. Materialize repro_assets MANIFEST symlinks into WORK_ROOT/_asset_view if standalone mounts are absent
manifest_map: Dict[str, str] = {}
if repro_dir is not None and (repro_dir / "MANIFEST.json").is_file():
    mdata = json.loads((repro_dir / "MANIFEST.json").read_text())
    for k, v in mdata.get("files", {}).items():
        if isinstance(v, dict) and "path" in v:
            manifest_map[k] = v["path"]
        elif isinstance(v, str):
            manifest_map[k] = v


def _materialize_from_repro(prefix: str, target_dir: Path) -> bool:
    if repro_dir is None:
        return False
    count = 0
    # Copy/link matching subfolder directly first if present (e.g., casmi26-v4b-models, casmi26-v2-pool)
    folder_aliases = {
        "v4b/": ["casmi26-v4b-models", "v4b"],
        "v2_pool/": ["casmi26-v2-pool", "v2_pool"],
        "casmi26-iceberg/": ["casmi26-iceberg"],
        "casmi26-glacier/": ["casmi26-glacier"],
    }
    for sub in folder_aliases.get(prefix, []):
        src_sub = repro_dir / sub
        if src_sub.is_dir():
            for src_file in src_sub.rglob("*"):
                if src_file.is_file():
                    rel = src_file.relative_to(src_sub)
                    _symlink_force(src_file, target_dir / rel)
                    count += 1
    # Apply MANIFEST mappings (handles deduplicated paths like v4b/code/casmi/* -> casmi26-v3-models/*, iceberg/shim -> glacier/shim, pubchem_tier)
    for k, rel_src in manifest_map.items():
        map_prefix = "iceberg/" if prefix == "casmi26-iceberg/" else prefix
        if k.startswith(map_prefix):
            sub_rel = k[len(map_prefix) :]
            src_file = repro_dir / rel_src
            if src_file.is_file():
                _symlink_force(src_file, target_dir / sub_rel)
                count += 1
    return count > 0


# Resolve V4B dir (must contain fe_A.pt, fe_B.pt, fe_D.pt, ranker_v4b.pkl, code/casmi, code/fe_v4)
if v4b_raw is not None and (v4b_raw / "ranker_v4b.pkl").is_file() and (v4b_raw / "code" / "casmi").is_dir():
    V4B_DIR = v4b_raw
else:
    V4B_DIR = ASSET_VIEW / "v4b"
    _materialize_from_repro("v4b/", V4B_DIR)

# Resolve V2_POOL dir
if v2_pool_raw is not None and (v2_pool_raw / "pool_fp.npy").is_file():
    V2_POOL_DIR = v2_pool_raw
elif repro_dir is not None and (repro_dir / "casmi26-v2-pool" / "pool_fp.npy").is_file():
    V2_POOL_DIR = repro_dir / "casmi26-v2-pool"
else:
    V2_POOL_DIR = ASSET_VIEW / "v2_pool"
    _materialize_from_repro("v2_pool/", V2_POOL_DIR)

# Resolve PUBCHEM_TIER dir
if pubchem_tier_raw is not None and (pubchem_tier_raw / "pc_mass.npy").is_file():
    PUBCHEM_TIER_DIR = pubchem_tier_raw
elif pop_prior_real is not None and (pop_prior_real / "casmi26-pubchem-tier" / "pc_mass.npy").is_file():
    PUBCHEM_TIER_DIR = pop_prior_real / "casmi26-pubchem-tier"
else:
    PUBCHEM_TIER_DIR = ASSET_VIEW / "pubchem_tier"
    _materialize_from_repro("pubchem_tier/", PUBCHEM_TIER_DIR)

# Resolve GLACIER + ICEBERG dir (materialize unified sim view if MANIFEST moved iceberg shims into glacier)
if repro_dir is not None and (repro_dir / "casmi26-iceberg" / "shim").is_dir():
    SIM_ASSETS_DIR = repro_dir
else:
    SIM_ASSETS_DIR = ASSET_VIEW / "sim_assets"
    if repro_dir is not None and (repro_dir / "casmi26-glacier").is_dir():
        _symlink_force(repro_dir / "casmi26-glacier", SIM_ASSETS_DIR / "casmi26-glacier")
    _materialize_from_repro("casmi26-iceberg/", SIM_ASSETS_DIR / "casmi26-iceberg")

# Resolve SPEC_CACHE files
SPEC_CACHE_DIR = None
if spec_cache_raw is not None:
    if (spec_cache_raw / "cache" / "spec_meta.parquet").is_file():
        SPEC_CACHE_DIR = spec_cache_raw / "cache"
    elif (spec_cache_raw / "spec_meta.parquet").is_file():
        SPEC_CACHE_DIR = spec_cache_raw

# Build unified_work view for casmi.Library / Pool
UNIFIED_WORK = ASSET_VIEW / "unified_work"
UNIFIED_WORK.mkdir(parents=True, exist_ok=True)
if SPEC_CACHE_DIR is not None:
    for f in SPEC_CACHE_DIR.iterdir():
        _symlink_force(f, UNIFIED_WORK / f.name)
if V2_POOL_DIR.is_dir():
    for f in V2_POOL_DIR.iterdir():
        _symlink_force(f, UNIFIED_WORK / f.name)

# Build pop_prior_view for CandidateView + keep FP_INDEX_DIR = pop_prior_real (NEVER symlinked for FingerprintIndex!)
POP_VIEW_DIR = ASSET_VIEW / "pop_prior_view"
POP_VIEW_DIR.mkdir(parents=True, exist_ok=True)
if pop_prior_real is not None and pop_prior_real.is_dir():
    for f in pop_prior_real.iterdir():
        if f.name != "casmi26-pubchem-tier":
            _symlink_force(f, POP_VIEW_DIR / f.name)
    if PUBCHEM_TIER_DIR.is_dir():
        _symlink_force(PUBCHEM_TIER_DIR, POP_VIEW_DIR / "casmi26-pubchem-tier")
FP_INDEX_DIR = pop_prior_real.resolve() if (pop_prior_real is not None and (pop_prior_real / "fingerprints-000.bin").is_file()) else None

# 3. Pre-Flight Verification Check
TEST_PARQUET = (comp_dir / "test.parquet") if comp_dir else None
SAMPLE_SUB = (comp_dir / "sample_submission.csv") if comp_dir else None

checks = [
    ("REQUIRED: competition test.parquet", TEST_PARQUET is not None and TEST_PARQUET.is_file(), TEST_PARQUET),
    ("REQUIRED: competition sample_submission.csv", SAMPLE_SUB is not None and SAMPLE_SUB.is_file(), SAMPLE_SUB),
    ("REQUIRED: v4b models (fe_A/B/D + ranker_v4b)", (V4B_DIR / "fe_A.pt").is_file() and (V4B_DIR / "fe_B.pt").is_file() and (V4B_DIR / "fe_D.pt").is_file() and (V4B_DIR / "ranker_v4b.pkl").is_file(), V4B_DIR),
    ("REQUIRED: v4b code (casmi + fe_v4)", (V4B_DIR / "code" / "casmi" / "engine.py").is_file() and (V4B_DIR / "code" / "fe_v4" / "v1engine.py").is_file(), V4B_DIR / "code"),
    ("REQUIRED: unified_work (pool + spec cache)", (UNIFIED_WORK / "pool_fp.npy").is_file() and (UNIFIED_WORK / "spec_meta.parquet").is_file(), UNIFIED_WORK),
    ("REQUIRED: pop_prior_view (pc_mass + priors)", (POP_VIEW_DIR / "casmi26-pubchem-tier" / "pc_mass.npy").is_file() and (POP_VIEW_DIR / "pool_lsid.npy").is_file(), POP_VIEW_DIR),
    ("REQUIRED: GLACIER simulator", (SIM_ASSETS_DIR / "casmi26-glacier" / "gl_runner.py").is_file() and (SIM_ASSETS_DIR / "casmi26-glacier" / "gl_fuse.py").is_file(), SIM_ASSETS_DIR / "casmi26-glacier"),
    ("REQUIRED: ICEBERG simulator", (SIM_ASSETS_DIR / "casmi26-iceberg" / "ice_runner.py").is_file() and (SIM_ASSETS_DIR / "casmi26-iceberg" / "fuse.py").is_file(), SIM_ASSETS_DIR / "casmi26-iceberg"),
    ("OPTIONAL: FingerprintIndex full 106M .bin shards", FP_INDEX_DIR is not None, FP_INDEX_DIR or "NOT FOUND (using local ECFP4+Pop fallback)"),
]

print("\n=== PRE-FLIGHT DATA SOURCE VERIFICATION ===")
missing_req = []
for name, ok, path in checks:
    status = "OK" if ok else "MISSING"
    print(f"  [{status:7s}] {name:46s} -> {path}")
    if name.startswith("REQUIRED") and not ok:
        missing_req.append(name)

if missing_req:
    raise FileNotFoundError(
        "Missing required CASMI26 data sources: "
        + ", ".join(missing_req)
        + ". Attach: competition data, dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets, "
        + "dmitriigluzdov/casmi26-pubchem-popularity-prior, ahmedberatozer/casmi26-spec-cache."
    )

# Configure imports cleanly
for p_ins in (str((V4B_DIR / "code" / "fe_v4").resolve()), str((V4B_DIR / "code").resolve())):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)
print(f"Pre-flight verification PASSED in {time.time() - T_NOTEBOOK_START:.1f}s\n")
"""


CELL2_HELPERS = r"""# Config & Self-Contained Pipeline Modules (A+B+D Trio, PubChemChannel, Merge, Sharded Simulators)
MU_POOL_POP = 0.15
TOP_N_MAIN = 45
TOP_K_PUBCHEM = 45
RERANK_TOP_N = 40
LAM_GLACIER = 0.50
LAM_ICEBERG = 0.50


@dataclass
class PriorConfig:
    lam_pop: float = 0.25
    w_lsid: float = 1.0
    w_lpmid: float = 1.0
    w_np: float = 1.0
    w_lotus: float = 0.5
    w_lsyn: float = 0.0
    w_bio_src: float = 0.0


@dataclass
class MergeConfig:
    lib_tau: float = 0.90
    rel_th: float = 600.0
    s_promo: float = 5.5
    pop_promo: float = 4.0
    s_early: float = 4.5
    agg_slots: Tuple[int, ...] = (2, 4, 6, 8, 10)
    gentle_slots: Tuple[int, ...] = (4, 8, 12, 16, 20)
    max_k: int = 45


PRIOR_CFG = PriorConfig()
MERGE_CFG = MergeConfig()
_SK_CACHE: Dict[str, str] = {}


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _z_arr(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if len(a) < 2 or a.std() <= 1e-9:
        return np.zeros_like(a)
    return (a - a.mean()) / a.std()


def compute_prior_vector(lsid, lpmid, np_flag, lotus_refs, lsynonyms, src_mask, cfg: PriorConfig) -> np.ndarray:
    pop = cfg.w_lsid * np.asarray(lsid, np.float32) + cfg.w_lpmid * np.asarray(lpmid, np.float32)
    if cfg.w_np != 0.0:
        pop = pop + cfg.w_np * (np.asarray(np_flag) > 0).astype(np.float32)
    if cfg.w_lotus != 0.0:
        pop = pop + cfg.w_lotus * np.log1p(np.asarray(lotus_refs, np.float64)).astype(np.float32)
    if cfg.w_lsyn != 0.0:
        pop = pop + cfg.w_lsyn * np.asarray(lsynonyms, np.float32)
    if cfg.w_bio_src != 0.0:
        pop = pop + cfg.w_bio_src * ((np.asarray(src_mask, np.int64) & 31) > 0).astype(np.float32)
    return pop


def _decode_ik14_array(arr) -> np.ndarray:
    raw = np.asarray(arr)
    out = np.empty(len(raw), dtype=object)
    for i, x in enumerate(raw):
        out[i] = x.decode("ascii", errors="ignore").strip("\x00") if isinstance(x, (bytes, np.bytes_)) else str(x)
    return out


class LookupBank:
    '''Drop-in replacement for casmi.fpnet.ModelBank that returns precomputed GPU logits in O(1).'''

    def __init__(self, nbits: int = 10226) -> None:
        self.nbits = nbits
        self._zs: Optional[np.ndarray] = None
        self._els: Optional[np.ndarray] = None
        self._zm: Optional[np.ndarray] = None
        self._elm: Optional[np.ndarray] = None
        self._call_idx: int = 0

    def set_query(self, zs: np.ndarray, els: np.ndarray, zm: np.ndarray, elm: np.ndarray) -> None:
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


def clean_query_spectra(spectra: List[dict], max_spectra: int = 16) -> List[dict]:
    from casmi.spectra import clean_peaks

    out = []
    for s in spectra[:max_spectra]:
        m, v = clean_peaks(np.asarray(s["mz"], np.float64), np.asarray(s["it"], np.float64), float(s["prec"]), 0.001, 512, 2.0)
        d = dict(s)
        d["mz"] = m
        d["it"] = v
        out.append(d)
    return out


def _run_fp_model_on_device(ckpt_path: Path, ckpt_tag: str, all_s: list, all_m: list, device: str, batch_size: int = 128):
    from casmi import fpnet6

    bank = fpnet6.ModelBank([str(ckpt_path)], device=device)
    zs, els = bank.logits_el(all_s, bs=batch_size)
    zm, elm = bank.logits_el(all_m, bs=batch_size)
    del bank
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return ckpt_tag, (zs.astype(np.float32), els.astype(np.float32), zm.astype(np.float32), elm.astype(np.float32))


def batch_predict_fp_trio(queries_spectra: Sequence[List[dict]], v4b_dir: Path, max_spectra: int = 16) -> dict:
    from fe_v4 import v1engine

    all_s, all_m, s_spans, m_spans, m_modes_list = [], [], [], [], []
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

    specs = [("A", v4b_dir / "fe_A.pt"), ("B", v4b_dir / "fe_B.pt"), ("D", v4b_dir / "fe_D.pt")]
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu >= 1 else ["cpu"]

    per_model = {}
    if len(devs) >= 2:
        # Place heavy DreamsFP fe_D on gpu0 and fe_A + fe_B sequentially on gpu1 concurrently
        def _run_gpu1():
            return [_run_fp_model_on_device(v4b_dir / "fe_A.pt", "A", all_s, all_m, devs[1]),
                    _run_fp_model_on_device(v4b_dir / "fe_B.pt", "B", all_s, all_m, devs[1])]
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_d = ex.submit(_run_fp_model_on_device, v4b_dir / "fe_D.pt", "D", all_s, all_m, devs[0], 96)
            fut_ab = ex.submit(_run_gpu1)
            tag_d, res_d = fut_d.result()
            per_model[tag_d] = res_d
            for tag, res in fut_ab.result():
                per_model[tag] = res
    else:
        for nm, ck in specs:
            tag, res = _run_fp_model_on_device(ck, nm, all_s, all_m, devs[0], 96)
            per_model[tag] = res

    return dict(per_model=per_model, s_spans=s_spans, m_spans=m_spans, m_modes=m_modes_list)


def assemble_query_model_views(preds: dict, qi: int) -> dict:
    s0, s1 = preds["s_spans"][qi]
    m0, m1 = preds["m_spans"][qi]
    modes = preds["m_modes"][qi]
    zs_list = [preds["per_model"][nm][0][s0:s1] for nm in ("A", "B", "D")]
    els_list = [preds["per_model"][nm][1][s0:s1] for nm in ("A", "B", "D")]
    zm_list = [preds["per_model"][nm][2][m0:m1] for nm in ("A", "B", "D")]
    elm_list = [preds["per_model"][nm][3][m0:m1] for nm in ("A", "B", "D")]
    eb_zs = np.mean([preds["per_model"][nm][0][s0:s1] for nm in ("A", "B")], axis=0)
    eb_els = np.mean([preds["per_model"][nm][1][s0:s1] for nm in ("A", "B")], axis=0)
    eb_zm = np.mean([preds["per_model"][nm][2][m0:m1] for nm in ("A", "B")], axis=0)
    eb_elm = np.mean([preds["per_model"][nm][3][m0:m1] for nm in ("A", "B")], axis=0)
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


def query_logit_trio(preds: dict, qi: int) -> np.ndarray:
    '''Exact Trio (A, B, D) logit vector preserving non-zero logit offsets and scaling to (A, B) reference std.'''
    m0, m1 = preds["m_spans"][qi]
    s0, s1 = preds["s_spans"][qi]
    vecs = []
    for nm in ("A", "B", "D"):
        zs, _, zm, _ = preds["per_model"][nm]
        v_s = zs[s0:s1].mean(0) if s1 > s0 else np.zeros(zs.shape[1], dtype=np.float32)
        v_m = zm[m0:m1].mean(0) if m1 > m0 else v_s
        v = 0.5 * (v_s + v_m)
        sd = float(v.std())
        if sd > 1e-6:
            v = v / sd
        vecs.append(v.astype(np.float32))
    if not vecs:
        return np.zeros(0, dtype=np.float32)
    out = np.mean(vecs, axis=0).astype(np.float32)
    ref_stds = []
    for nm in ("A", "B"):
        zs, _, zm, _ = preds["per_model"][nm]
        v_s = zs[s0:s1].mean(0) if s1 > s0 else np.zeros(zs.shape[1], dtype=np.float32)
        v_m = zm[m0:m1].mean(0) if m1 > m0 else v_s
        ref_stds.append(float((0.5 * (v_s + v_m)).std()))
    ref_sd = float(np.mean(ref_stds))
    cur_sd = float(out.std())
    if cur_sd > 1e-6 and ref_sd > 1e-6:
        out = (out * (ref_sd / cur_sd)).astype(np.float32)
    return out


class PubChemChannel:
    '''Mass-window PubChem retrieval with symlink-safe chunked FingerprintIndex GPU scoring or ECFP4+Pop fallback.'''

    def __init__(self, pop_dir: Path, bits: np.ndarray, pool_keys: Set[str], fp_index_dir: Optional[Path] = None, device: str = "cuda") -> None:
        self.pop_dir = Path(pop_dir)
        self.bits = np.asarray(bits, dtype=np.int64)
        self.nbits = len(self.bits)
        self.pool_keys = set(pool_keys)
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        fi_mod = _load_py_module("pc_fingerprint_index", self.pop_dir / "fingerprint_index.py")
        self.view = fi_mod.CandidateView(self.pop_dir)
        self.has_fp_shards = fp_index_dir is not None and (Path(fp_index_dir) / "fingerprints-000.bin").is_file()
        self.fp_index = fi_mod.FingerprintIndex(Path(fp_index_dir).resolve(), collection="pubchem") if self.has_fp_shards else None
        self.sel_ecfp4 = np.where(self.bits < 4096)[0]
        self.raw_ecfp4 = self.bits[self.sel_ecfp4]

    def _unpack_gpu_score(self, fp_packed: np.ndarray, z: np.ndarray, chunk: int = 8192) -> np.ndarray:
        n = len(fp_packed)
        if n == 0:
            return np.zeros(0, np.float32)
        if self.device == "cuda":
            z_t = torch.as_tensor(z, dtype=torch.float32, device="cuda")
            shifts = torch.arange(7, -1, -1, device="cuda", dtype=torch.uint8)
            out = np.empty(n, dtype=np.float32)
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                pk = torch.as_tensor(np.ascontiguousarray(fp_packed[s:e]), device="cuda", dtype=torch.uint8)
                bits = ((pk.unsqueeze(-1) >> shifts) & 1).reshape(e - s, -1)[:, : self.nbits].float()
                out[s:e] = (bits @ z_t).cpu().numpy()
            return out
        bits = np.unpackbits(fp_packed, axis=1)[:, : self.nbits].astype(np.float32)
        return (bits @ z.astype(np.float32)).astype(np.float32)

    def _ecfp4_partial_scores(self, smiles_list: Sequence[str], z_ecfp4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        from casmi import chem

        Chem = chem._rdkit()["Chem"]
        gen = chem._fp_gens()["ecfp4"]
        n = len(smiles_list)
        E = np.zeros((n, len(self.raw_ecfp4)), dtype=np.float32)
        ok = np.zeros(n, dtype=bool)
        for i, s in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(str(s))
            if mol is None:
                continue
            E[i] = gen.GetFingerprintAsNumPy(mol)[self.raw_ecfp4]
            ok[i] = True
        sc = E @ z_ecfp4.astype(np.float32)
        sc[~ok] = -1e9
        return sc, ok

    def retrieve_and_rank(
        self,
        target_mass: float,
        z_vec: np.ndarray,
        prior_cfg: PriorConfig,
        ppm: float = 10.0,
        fallback_ppm: float = 25.0,
        n1_full: int = 5000,
        n1_ecfp: int = 400,
        union_pop: int = 200,
        max_ecfp_scan: int = 3000,
        top_k: int = 45,
    ) -> dict:
        from casmi import chem

        empty = dict(smiles=[], keys=[], formulas=[], scores=[], fz_top=None, top_sc=None, top_pop=0.0, n_win=0)
        if not np.isfinite(target_mass) or target_mass <= 0 or len(z_vec) != self.nbits:
            return empty

        fields = ("lsid", "lpmid", "np", "lotus_refs", "lsynonyms", "src_mask", "ik14")
        hits = self.view.window(target_mass, ppm=ppm, fields=fields, smiles=True)
        if len(hits["mass"]) == 0 and fallback_ppm > ppm:
            hits = self.view.window(target_mass, ppm=fallback_ppm, fields=fields, smiles=True)
        n_win = len(hits["mass"])
        if n_win == 0:
            return empty

        origin = hits["origin"].astype(np.uint8)
        source_row = hits["source_row"].astype(np.int64)
        smiles_arr = hits["smiles"]
        ik14_arr = _decode_ik14_array(hits["ik14"].filled(b""))
        lsid = np.asarray(hits["lsid"].filled(0.0), dtype=np.float32)
        lpmid = np.asarray(hits["lpmid"].filled(0.0), dtype=np.float32)
        np_fl = np.asarray(hits["np"].filled(0), dtype=np.uint8)
        lotus = np.asarray(hits["lotus_refs"].filled(0), dtype=np.int32)
        lsyn = np.asarray(hits["lsynonyms"].filled(0.0), dtype=np.float32)
        src_mask = np.asarray(hits["src_mask"].filled(0), dtype=np.int64)
        pop_raw = compute_prior_vector(lsid, lpmid, np_fl, lotus, lsyn, src_mask, prior_cfg)

        if self.has_fp_shards:
            tier_mask = origin == 0
            fz = np.full(n_win, -np.inf, dtype=np.float32)
            formulas = np.empty(n_win, dtype=object)
            formulas[:] = ""
            if tier_mask.any():
                tier_rows = source_row[tier_mask]
                n_tier = len(tier_rows)
                tier_fz = np.empty(n_tier, dtype=np.float32)
                tier_fm: List[str] = []
                for s in range(0, n_tier, 16384):
                    e = min(s + 16384, n_tier)
                    packed, fm_bytes, status = self.fp_index.get(tier_rows[s:e], view="public")
                    cfz = self._unpack_gpu_score(packed, z_vec)
                    cfz[status != 0] = -np.inf
                    tier_fz[s:e] = cfz
                    tier_fm.extend(b.decode("ascii", errors="ignore").strip("\x00") for b in fm_bytes)
                fz[tier_mask] = tier_fz
                formulas[tier_mask] = tier_fm
            for idx in np.flatnonzero(~tier_mask):
                s = str(smiles_arr[idx])
                rfp = chem.raw_fingerprint(s)
                p = chem.mol_props(s)
                if rfp is not None and p is not None:
                    fz[idx] = float(rfp[self.bits].astype(np.float32) @ z_vec)
                    formulas[idx] = p[0]
            ok_idx = np.flatnonzero(np.isfinite(fz))
            if len(ok_idx) > n1_full:
                top_fz = ok_idx[np.argpartition(-fz[ok_idx], n1_full - 1)[:n1_full]]
                k_pop = min(union_pop, len(ok_idx))
                top_pop = ok_idx[np.argpartition(-pop_raw[ok_idx], k_pop - 1)[:k_pop]]
                short = np.union1d(top_fz, top_pop)
            else:
                short = ok_idx
            fz_short = fz[short]
            form_short = formulas[short]
        else:
            if n_win > max_ecfp_scan:
                k_keep = min(1000, n_win)
                pop_idx = np.argpartition(-pop_raw, k_keep - 1)[:k_keep]
                rem_mask = np.ones(n_win, dtype=bool)
                rem_mask[pop_idx] = False
                rem_idx = np.flatnonzero(rem_mask)
                rng = np.random.default_rng(42)
                take = min(max_ecfp_scan - len(pop_idx), len(rem_idx))
                samp = rng.choice(rem_idx, size=take, replace=False) if take > 0 else np.empty(0, dtype=np.int64)
                scan_idx = np.concatenate([pop_idx, samp])
            else:
                scan_idx = np.arange(n_win, dtype=np.int64)

            sc_ecfp4, ok_scan = self._ecfp4_partial_scores([smiles_arr[i] for i in scan_idx], z_vec[self.sel_ecfp4])
            valid_pos = np.flatnonzero(ok_scan)
            if len(valid_pos) == 0:
                return empty
            k1 = min(n1_ecfp, len(valid_pos))
            top_e = valid_pos[np.argpartition(-sc_ecfp4[valid_pos], k1 - 1)[:k1]]
            kp = min(union_pop, len(valid_pos))
            top_p = valid_pos[np.argpartition(-pop_raw[scan_idx[valid_pos]], kp - 1)[:kp]]
            short_cand = scan_idx[np.union1d(top_e, top_p)]

            valid_s, fps_l, forms_l = [], [], []
            for idx in short_cand:
                s = str(smiles_arr[idx])
                rfp = chem.raw_fingerprint(s)
                p = chem.mol_props(s)
                if rfp is not None and p is not None:
                    valid_s.append(idx)
                    fps_l.append(rfp[self.bits].astype(np.uint8))
                    forms_l.append(p[0])
            if not valid_s:
                return empty
            short = np.asarray(valid_s, dtype=np.int64)
            fz_short = self._unpack_gpu_score(np.packbits(np.stack(fps_l, axis=0), axis=1), z_vec)
            form_short = np.asarray(forms_l, dtype=object)

        ok = np.isfinite(fz_short)
        if not ok.any():
            return empty
        f = fz_short[ok].astype(np.float64)
        z_score = (f - f.mean()) / (f.std() + 1e-9)
        pop_ok = pop_raw[short][ok].astype(np.float64)
        sc = z_score + prior_cfg.lam_pop * pop_ok
        order = np.argsort(-sc, kind="stable")

        ik_ok = ik14_arr[short][ok]
        smi_ok = np.asarray([smiles_arr[i] for i in short], dtype=object)[ok]
        fm_ok = form_short[ok]

        out_smi, out_keys, out_form, out_sc = [], [], [], []
        seen: Set[str] = set()
        fz_top, top_sc, top_pop = None, None, 0.0
        for j in order:
            ik = str(ik_ok[j])
            smi = str(smi_ok[j])
            sk = _SK_CACHE.get(smi)
            if sk is None:
                sk = chem.score_key(smi) or ik
                _SK_CACHE[smi] = sk
            if not sk or sk in seen:
                continue
            seen.add(sk)
            if sk in self.pool_keys or ik in self.pool_keys:
                continue
            if top_sc is None:
                top_sc = float(sc[j])
                top_pop = float(pop_ok[j])
            if fz_top is None or float(f[j]) > fz_top:
                fz_top = float(f[j])
            out_smi.append(smi)
            out_keys.append(sk)
            out_form.append(str(fm_ok[j]))
            out_sc.append(float(sc[j]))
            if len(out_smi) >= top_k:
                break
        return dict(smiles=out_smi, keys=out_keys, formulas=out_form, scores=out_sc, fz_top=fz_top, top_sc=top_sc, top_pop=top_pop, n_win=n_win)


def _interleave(base_items: List[dict], pc_items: List[dict], slots: Tuple[int, ...], max_k: int) -> List[dict]:
    bk = {x["key"] for x in base_items}
    pcs = [x for x in pc_items if x["key"] not in bk]
    out, bi, pj, slot_set = [], 0, 0, set(slots)
    for pos in range(1, max_k + 1):
        if pos in slot_set and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base_items):
            out.append(base_items[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out[:max_k]


def merge_main_and_pubchem(main_items: List[dict], pc_res: dict, lib_max: float, best_pool_fz: float, cfg: MergeConfig) -> List[dict]:
    if not pc_res["smiles"] or lib_max >= cfg.lib_tau:
        return main_items[: cfg.max_k]
    pc_items = [
        dict(smiles=s, key=k, formula=f, score=sc, source="pubchem")
        for s, k, f, sc in zip(pc_res["smiles"], pc_res["keys"], pc_res["formulas"], pc_res["scores"])
    ]
    fz_top = pc_res["fz_top"]
    rel = (fz_top - best_pool_fz) if (fz_top is not None and np.isfinite(best_pool_fz)) else 1e9
    top_sc = pc_res["top_sc"] if pc_res["top_sc"] is not None else -1e9
    top_pop = pc_res["top_pop"]
    if top_sc > cfg.s_promo and top_pop >= cfg.pop_promo:
        fallback = cfg.agg_slots if rel > cfg.rel_th else cfg.gentle_slots
        usual = _interleave(main_items, pc_items, fallback, max_k=cfg.max_k)
        lead = pc_items[0]
        return ([lead] + [x for x in usual if x["key"] != lead["key"]])[: cfg.max_k]
    if top_sc > cfg.s_early or rel > cfg.rel_th:
        return _interleave(main_items, pc_items, cfg.agg_slots, max_k=cfg.max_k)
    return _interleave(main_items, pc_items, cfg.gentle_slots, max_k=cfg.max_k)


def run_single_sim_sharded(
    sim_name: str,
    repro_dir: Path,
    raw_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    workdir: Path,
    budget_per_gpu_s: float,
    wheels_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    ice_pkg = repro_dir / "casmi26-iceberg"
    gl_pkg = repro_dir / "casmi26-glacier"
    fuse = _load_py_module("ice_fuse", ice_pkg / "fuse.py")
    gl_fuse = _load_py_module("gl_fuse", gl_pkg / "gl_fuse.py")
    items = fuse.build_ice_input(raw_df, cands_by_mid, covered_only=True)
    # Filter to molecules that have >= 1 covered positive [M+H]+/[M+Na]+ spectrum
    items = [it for it in items if it.get("spectra")]
    if not items:
        return {}
    workdir.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu >= 1 else ["cpu"]
    if len(devs) == 1 or len(items) < 2:
        devs, shards = [devs[0]], [items]
    else:
        shards = [items[i :: len(devs)] for i in range(len(devs))]

    def _run_shard(idx: int, dev: str, shard_items: list):
        sub_dir = workdir / f"{sim_name}_gpu{idx}"
        if sim_name == "glacier":
            return gl_fuse.run_gl(str(gl_pkg), shard_items, workdir=str(sub_dir), device=dev, budget_s=budget_per_gpu_s, site="none", wheels=str(wheels_dir) if wheels_dir else None, extra_args=["--any-rdkit"])
        return fuse.run_ice(str(ice_pkg), shard_items, workdir=str(sub_dir), device=dev, budget_s=budget_per_gpu_s, site="none", extra_args=["--any-rdkit"])

    merged: Dict[str, Dict[str, Optional[float]]] = {}
    if len(devs) > 1:
        with ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for out in ex.map(lambda args: _run_shard(*args), [(i, d, s) for i, (d, s) in enumerate(zip(devs, shards)) if s]):
                merged.update(out)
    else:
        merged.update(_run_shard(0, devs[0], shards[0]))
    return merged
"""


CELL3_STAGE1 = r"""# Stage 1: Parse test.parquet & sample_submission.csv -> Run Batched GPU FP Trio (A+B+D)
from casmi import chem

sample_df = pd.read_csv(SAMPLE_SUB)
test_df = pd.read_parquet(TEST_PARQUET)
target_mids = [str(x) for x in sample_df["molecule_id"].tolist()]
print(f"Loaded sample_submission ({len(target_mids)} molecules) & test.parquet ({len(test_df)} spectra rows)", flush=True)


def _parse_ce(val) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (list, tuple, np.ndarray)):
        vals = [float(v) for v in val if v is not None and np.isfinite(float(v))]
        return float(np.mean(vals)) if vals else float("nan")
    try:
        v = float(val)
        return v if np.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


# Group test_df rows by molecule_id preserving exact sample_submission order
grouped_rows: Dict[str, List[dict]] = {m: [] for m in target_mids}
for r in test_df.itertuples(index=False):
    mid = str(r.molecule_id)
    if mid in grouped_rows:
        grouped_rows[mid].append(r._asdict() if hasattr(r, "_asdict") else {k: getattr(r, k) for k in test_df.columns})

queries: List[dict] = []
for mid in target_mids:
    rows = grouped_rows.get(mid, [])
    specs, masses = [], []
    for r in rows[:16]:
        raw_mz = r.get("ms2_mzs")
        raw_it = r.get("ms2_normalized_intensities")
        mz_arr = np.asarray([] if raw_mz is None else raw_mz, dtype=np.float64)
        it_arr = np.asarray([] if raw_it is None else raw_it, dtype=np.float64)
        prec = float(r.get("precursor_mz", np.nan))
        if not np.isfinite(prec) or prec <= 0 or len(mz_arr) == 0:
            continue
        ad = str(r.get("adduct") or "<unk>")
        if ad in chem.ADDUCTS:
            nm = float(chem.neutral_mass(np.array([prec]), np.array([ad], dtype=object))[0])
            if np.isfinite(nm) and nm > 0:
                masses.append(nm)
        pol = 1 if str(r.get("ionization_mode", "positive")).lower().startswith("pos") else -1
        ce = _parse_ce(r.get("collision_energy_ev"))
        if not np.isfinite(ce):
            ce = _parse_ce(r.get("collision_energy_orig"))
        instr = str(r.get("instrument_type") or "QTOF")
        specs.append(dict(mz=mz_arr, it=it_arr, mode=pol, adduct=ad, prec=prec, ce=ce, ce_n=1, instrument=instr))

    if not masses and specs:
        # Fallback neutral-mass estimate when adduct string is unfamiliar
        masses = [float(s["prec"] - s["mode"] * 1.007276) for s in specs if s["prec"] > 2.0]
    target_mass = float(np.median(masses)) if masses else 0.0
    queries.append(dict(mid=mid, target=target_mass, spectra=specs))

t_s1 = time.time()
fp_preds = batch_predict_fp_trio([q["spectra"] for q in queries], V4B_DIR, max_spectra=16)
print(f"[Stage 1] Batched GPU FP Trio (A+B+D) finished for {len(queries)} queries in {time.time() - t_s1:.2f}s", flush=True)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""


CELL4_STAGE2_3 = r"""# Stage 2 & 3: Main Pool V1FE + ranker_v4b + pool_pop=0.15, followed by PubChem 106M + Relaxed Merge
import importlib
from casmi import engine as engmod, library, pool as poolmod, ranker as rankmod
from fe_v4 import ctxlib, hooks_v1, v1engine

t_s2 = time.time()
P = poolmod.Pool(str(UNIFIED_WORK), load_frag=True, verbose=True)
L = library.Library(str(UNIFIED_WORK), verbose=True)
train_fp = np.load(UNIFIED_WORK / "train_fp_sel.npy", mmap_mode="r")
rk = rankmod.RankerBag.load(str(V4B_DIR / "ranker_v4b.pkl"))

# Load pool popularity vectors aligned 1-to-1 with 710,701 Pool rows
pool_pop = {
    "lsid": np.load(POP_VIEW_DIR / "pool_lsid.npy", mmap_mode="r"),
    "lpmid": np.load(POP_VIEW_DIR / "pool_lpmid.npy", mmap_mode="r"),
    "np": np.load(POP_VIEW_DIR / "pool_np.npy", mmap_mode="r"),
    "lotus_refs": np.load(POP_VIEW_DIR / "pool_lotus_refs.npy", mmap_mode="r"),
    "lsynonyms": np.load(POP_VIEW_DIR / "pool_lsynonyms.npy", mmap_mode="r"),
    "src_mask": np.load(POP_VIEW_DIR / "pool_src_mask.npy", mmap_mode="r"),
}
pool_pop_cfg = PriorConfig(lam_pop=MU_POOL_POP, w_np=0.0, w_lotus=0.0)
assert len(pool_pop["lsid"]) == len(P.key), f"Pool popularity mismatch: {len(pool_pop['lsid'])} != {len(P.key)}"

# Initialize sequential V1FE with zero-GPU LookupBank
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

from casmi.engine import FEATURES as F1

# Initialize PubChemChannel (GPU 106M FingerprintIndex when .bin shards exist; ECFP4+Pop locally)
pc_chan = PubChemChannel(
    POP_VIEW_DIR,
    P.bits,
    set(P.key),
    fp_index_dir=FP_INDEX_DIR,
    device="cuda" if torch.cuda.is_available() else "cpu",
)
print(f"[Stage 2/3] Initialized V1FE + PubChemChannel (full_106m_shards={pc_chan.has_fp_shards}) in {time.time() - t_s2:.1f}s", flush=True)

# Top-level fallback pool SMILES sorted by lsid+lpmid for rare empty-window safety backfill
pool_base_prior = pool_pop["lsid"].astype(np.float32) + pool_pop["lpmid"].astype(np.float32)
FALLBACK_POOL_SMILES = [str(P.smiles[i]) for i in np.argsort(-pool_base_prior)[:50]]

merged_by_mid: Dict[str, List[dict]] = {}
lib_max_by_mid: Dict[str, float] = {}
t_loop = time.time()

for qi, q in enumerate(queries):
    mid = q["mid"]
    specs = q["spectra"]
    target = q["target"]
    if not specs or target <= 0:
        merged_by_mid[mid] = []
        lib_max_by_mid[mid] = 0.0
        continue

    # V1FE Main Engine
    qv = assemble_query_model_views(fp_preds, qi)
    lookup.set_query(qv["eb_zs"], qv["eb_els"], qv["eb_zm"], qv["eb_elm"])

    def _patched_mv(prep, _qv=qv):
        return _qv["z_s"], _qv["el_s"], _qv["z_m"], _qv["el_m"], _qv["m_modes"]

    V.model_views = _patched_mv
    hooks_v1.reset(E1)
    C, X, info = E1.run(specs, target)
    lib_max = float(info.get("lib_max", 0.0))
    lib_max_by_mid[mid] = lib_max

    z_trio = query_logit_trio(fp_preds, qi)
    main_items: List[dict] = []
    best_pool_fz = -np.inf

    if len(C.pid) > 0:
        rec, prep = V.context(specs, target, C, X)
        F, names = V.features(V.view(rec, prep, target, C, X, list(F1)))
        all_names = list(F1) + list(names)
        pos_map = {n: i for i, n in enumerate(all_names)}
        XF = np.ascontiguousarray(np.concatenate([X, F], axis=1)[:, [pos_map[n] for n in rk.features]], dtype=np.float32)
        rk_scores = rk.predict(XF).astype(np.float64)

        order = np.argsort(-rk_scores, kind="stable")
        seen_k, idx_sel = set(), []
        for idx in order:
            k = str(C.key[idx])
            if k not in seen_k:
                seen_k.add(k)
                idx_sel.append(idx)
            if len(idx_sel) >= TOP_N_MAIN:
                break
        idx_arr = np.asarray(idx_sel, dtype=np.int64)
        z_main = _z_arr(rk_scores[idx_arr])
        pids = C.pid[idx_arr]
        is_gen = pids < 0
        pos_pids = np.maximum(pids, 0)
        pvec = compute_prior_vector(
            pool_pop["lsid"][pos_pids],
            pool_pop["lpmid"][pos_pids],
            pool_pop["np"][pos_pids],
            pool_pop["lotus_refs"][pos_pids],
            pool_pop["lsynonyms"][pos_pids],
            pool_pop["src_mask"][pos_pids],
            pool_pop_cfg,
        )
        pvec[is_gen] = 0.0
        final_main = z_main + MU_POOL_POP * pvec
        pool_pos = np.where(~is_gen)[0]
        gen_pos = np.where(is_gen)[0]
        new_ord = np.empty(len(idx_arr), dtype=np.int64)
        new_ord[gen_pos] = gen_pos
        new_ord[pool_pos] = pool_pos[np.argsort(-final_main[pool_pos], kind="stable")]

        for i_row, fsc in zip(idx_arr[new_ord], final_main[new_ord]):
            main_items.append(
                dict(
                    smiles=str(C.smiles[i_row]),
                    key=str(C.key[i_row]),
                    formula=str(C.formula[i_row]),
                    score=float(fsc),
                    source="gen" if C.pid[i_row] < 0 else "pool",
                )
            )
        if len(z_trio) == P.nbits:
            pool_only_pids = C.pid[C.pid >= 0]
            gen_mask = C.pid < 0
            fz_vals = []
            if len(pool_only_pids):
                fz_vals.append(float(np.max(P.fps(pool_only_pids).astype(np.float32) @ z_trio)))
            if gen_mask.any() and hasattr(C, "fp") and C.fp is not None:
                fz_vals.append(float(np.max(C.fp[gen_mask].astype(np.float32) @ z_trio)))
            if fz_vals:
                best_pool_fz = max(fz_vals)

    # Stage 3: PubChem 106M Channel + Relaxed Gated Merge (skip if lib_max >= lib_tau)
    if lib_max >= MERGE_CFG.lib_tau or len(z_trio) != P.nbits:
        merged_by_mid[mid] = main_items[: MERGE_CFG.max_k]
    else:
        pc_res = pc_chan.retrieve_and_rank(target, z_trio, prior_cfg=PRIOR_CFG, top_k=TOP_K_PUBCHEM)
        merged_by_mid[mid] = merge_main_and_pubchem(main_items, pc_res, lib_max, best_pool_fz, cfg=MERGE_CFG)

    if (qi + 1) % 50 == 0 or (qi + 1) == len(queries):
        print(f"  Processed {qi + 1}/{len(queries)} queries ({time.time() - t_loop:.1f}s)", flush=True)

# Release Pool, Library & PubChemChannel before launching simulator subprocesses
del P, L, train_fp, rk, pool_pop, V, E1, lookup, pc_chan, fp_preds
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""


CELL5_STAGE4 = r"""# Stage 4: Dual-GPU Sharded GLACIER + Budget-Guarded Dual-GPU Sharded ICEBERG Reranking
gl_fuse = _load_py_module("gl_fuse", SIM_ASSETS_DIR / "casmi26-glacier" / "gl_fuse.py")
ice_fuse = _load_py_module("ice_fuse", SIM_ASSETS_DIR / "casmi26-iceberg" / "fuse.py")

# Prioritize uncertain (non-library-hit: lib_max < 0.90) covered queries FIRST for simulators
ordered_mids = sorted(target_mids, key=lambda m: (1 if lib_max_by_mid.get(m, 0.0) >= 0.90 else 0))
cands_by_mid: Dict[str, List[str]] = {}
for mid in ordered_mids:
    its = merged_by_mid.get(mid, [])
    if len(its) < 2:
        continue
    c_smis = ice_fuse.ice_candidates([it["smiles"] for it in its], [it["formula"] for it in its], top_n=RERANK_TOP_N)
    if c_smis:
        cands_by_mid[mid] = c_smis

sim_workdir = WORK_ROOT / "_sim_work"
sim_workdir.mkdir(parents=True, exist_ok=True)
gl_out: Dict[str, Dict[str, Optional[float]]] = {}
ice_out: Dict[str, Dict[str, Optional[float]]] = {}

reserve_final_s = 300.0
elapsed_s = time.time() - T_NOTEBOOK_START
rem_s = max(0.0, MAX_RUNTIME_S - elapsed_s - reserve_final_s)

if cands_by_mid and rem_s > 60.0:
    gl_budget = min(rem_s * 0.45, 7200.0)
    print(f"[Stage 4a] Running dual-GPU sharded GLACIER on {len(cands_by_mid)} isomer-grouped queries (budget={gl_budget:.0f}s/GPU)", flush=True)
    t_gl = time.time()
    gl_out = run_single_sim_sharded(
        "glacier",
        SIM_ASSETS_DIR,
        test_df,
        cands_by_mid,
        sim_workdir,
        budget_per_gpu_s=gl_budget,
        wheels_dir=SIM_ASSETS_DIR / "casmi26-iceberg" / "wheels",
    )
    print(f"[Stage 4a] GLACIER completed ({len(gl_out)}/{len(cands_by_mid)} mids) in {time.time() - t_gl:.1f}s", flush=True)

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

elapsed_s = time.time() - T_NOTEBOOK_START
rem_s = max(0.0, MAX_RUNTIME_S - elapsed_s - reserve_final_s)
if cands_by_mid and rem_s > 120.0:
    ice_budget = min(rem_s * 0.85, 14400.0)
    print(f"[Stage 4b] Running dual-GPU sharded ICEBERG on {len(cands_by_mid)} queries (budget={ice_budget:.0f}s/GPU)", flush=True)
    t_ice = time.time()
    ice_out = run_single_sim_sharded(
        "iceberg",
        SIM_ASSETS_DIR,
        test_df,
        cands_by_mid,
        sim_workdir,
        budget_per_gpu_s=ice_budget,
    )
    print(f"[Stage 4b] ICEBERG completed ({len(ice_out)}/{len(cands_by_mid)} mids) in {time.time() - t_ice:.1f}s", flush=True)

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Apply within-formula simulator fusion preserving continuous raw scores
final_ranked_by_mid: Dict[str, List[str]] = {}
for mid in target_mids:
    its = merged_by_mid.get(mid, [])
    if len(its) >= 2:
        smis = [it["smiles"] for it in its]
        keys = [it["key"] for it in its]
        raw_scores = [float(it["score"]) for it in its]
        formulas = [it["formula"] for it in its]
        ord_idx = gl_fuse.rerank_multi(
            smis,
            keys,
            raw_scores,
            formulas,
            [gl_out.get(mid, {}), ice_out.get(mid, {})],
            [LAM_GLACIER, LAM_ICEBERG],
            top_n=RERANK_TOP_N,
        )
        final_ranked_by_mid[mid] = [smis[i] for i in ord_idx]
    else:
        final_ranked_by_mid[mid] = [it["smiles"] for it in its]
"""


CELL6_STAGE5 = r"""# Stage 5: Canonical RDKit SMILES, Strict 2D IK14 Deduplication, Backfill, Write & Verify submission.csv
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")


def _canon_and_ik14(smi: str) -> Optional[Tuple[str, str]]:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    can = Chem.MolToSmiles(mol, canonical=True)
    ik = Chem.MolToInchiKey(mol)
    if not ik or len(ik) < 14:
        return None
    return can, ik[:14]


FALLBACK_CANON: List[Tuple[str, str]] = []
for s in FALLBACK_POOL_SMILES:
    res = _canon_and_ik14(s)
    if res is not None and res[1] not in {x[1] for x in FALLBACK_CANON}:
        FALLBACK_CANON.append(res)
    if len(FALLBACK_CANON) >= 25:
        break

pred_col = [c for c in sample_df.columns if c != "molecule_id"][0]
sub_rows = []
for mid in target_mids:
    seen_ik: Set[str] = set()
    kept_smis: List[str] = []
    for raw_s in final_ranked_by_mid.get(mid, []):
        res = _canon_and_ik14(raw_s)
        if res is None:
            continue
        can_s, ik14 = res
        if ik14 in seen_ik:
            continue
        seen_ik.add(ik14)
        kept_smis.append(can_s)
        if len(kept_smis) >= 25:
            break
    # Safety backfill if fewer than 1 (or backfill up to 25) using valid high-prior pool SMILES
    for fb_s, fb_ik in FALLBACK_CANON:
        if len(kept_smis) >= 25:
            break
        if fb_ik not in seen_ik:
            seen_ik.add(fb_ik)
            kept_smis.append(fb_s)
    sub_rows.append({"molecule_id": mid, pred_col: ";".join(kept_smis[:25])})

sub_df = pd.DataFrame(sub_rows)
sub_df.to_csv(OUT_SUBMISSION, index=False)

# Embedded self-verification matching src/verify_submission.py
assert list(sub_df.columns) == list(sample_df.columns), f"Bad columns: {list(sub_df.columns)} != {list(sample_df.columns)}"
assert len(sub_df) == len(sample_df), f"Row count mismatch: {len(sub_df)} != {len(sample_df)}"
assert (sub_df["molecule_id"].astype(str).values == sample_df["molecule_id"].astype(str).values).all(), "molecule_id order mismatch"
assert sub_df[pred_col].isna().sum() == 0, f"NaNs found in {pred_col}"

n_cands = []
for idx, row in sub_df.iterrows():
    parts = [p.strip() for p in str(row[pred_col]).split(";") if p.strip()]
    assert 1 <= len(parts) <= 25, f"Row {idx} invalid candidate count {len(parts)}"
    iks = set()
    for s in parts:
        mol = Chem.MolFromSmiles(s)
        assert mol is not None, f"Row {idx} invalid SMILES: {s}"
        ik14 = Chem.MolToInchiKey(mol)[:14]
        assert ik14 not in iks, f"Row {idx} duplicate ik14 {ik14}"
        iks.add(ik14)
    n_cands.append(len(parts))

print(
    f"[PASS] Wrote & verified {OUT_SUBMISSION} ({len(sub_df)} rows, "
    f"mean_cands={np.mean(n_cands):.1f}, min={min(n_cands)}, max={max(n_cands)}) "
    f"in {time.time() - T_NOTEBOOK_START:.1f}s total."
)
"""


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13.16",
            },
        },
        "cells": [
            {**c, "id": f"casmi-cell-{i}"}
            for i, c in enumerate(
                [
                    _md_cell(CELL0_MD),
                    _code_cell(CELL1_PREFLIGHT),
                    _code_cell(CELL2_HELPERS),
                    _code_cell(CELL3_STAGE1),
                    _code_cell(CELL4_STAGE2_3),
                    _code_cell(CELL5_STAGE4),
                    _code_cell(CELL6_STAGE5),
                ]
            )
        ],
    }
    out_path = REPO_ROOT / "submission.ipynb"
    out_path.write_text(json.dumps(nb, indent=2) + "\n")
    print(f"Wrote {out_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
