"""Generate the self-contained, offline-ready Kaggle submission notebook `/root/enveda-casmi-2026/submission.ipynb`."""

from __future__ import annotations

import json
from pathlib import Path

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


CELL0_MD = r"""# Enveda CASMI 2026 — Dual-Engine SOTA + Multi-Layer Reranking (`submission.ipynb`)

Self-contained offline Kaggle inference notebook implementing the Phase-3 winning 8-stage architecture:
1. **Engine 1 (`A+B+D` FP Trio -> `V1FE + ranker_v4b` -> 106M PubChem `FingerprintIndex`):** Includes PR #1 Bug #1/#2/#3 fixes (`lock_pool_pop_on_lib=True`, `rel_th=150`, `w_lsyn=0.5`, 6 interleave slots, preserving continuous logits).
2. **Engine 2 (`prvsiyan + megayak` on B4+ Pool):** Dual-GPU FPNet + `8 pv` & `12 ours` `HistGradientBoostingClassifier` rankers over `COCONUT + ChEBI/LMSD + PubChemLite CC0 + Train` (`1.14M` structures).
3. **Adaptive-$\alpha$ Fusion + Simulators + Uncovered MetFrag Fallback:** Dynamically sets $\alpha=0.85$ when Engine 1 surfaces generative candidates or Engine 2 is uncertain, else $\alpha=0.60$, followed by dual-GPU sharded `GLACIER + ICEBERG` (`gl_ice_avg=0.50`) and lightweight MetFrag-lite tie-breaking on simulator-uncovered (`[M-H]-`-only) queries.
4. **Clean `ExtLib` Overlay:** NIST-filtered GNPS + MassBank harmonized exact-mass spectral cosine overlay (`Tier 1 >= 0.85`, `Tier 2 >= 0.75`, `override_lib_tau=0.95`).
5. **Cross-Modal Neural Scorers Ensemble:** Batched GPU scoring (`v8`, `own`, `x1full`, `timstof`) via on-GPU `bits_lut` bit-unpacking ($\lambda=0.40$).
6. **`D-L1` Anchored Molecular Network + `FR 3-25` Fragment Re-Ranker:** Consensus `spec_cache` graph propagation + GPU `FRNet` (`W=2.0`).
7. **Chemical Hygiene (`Formula Guard` + `E180X 1.1` + `UNIQ 1.1`):** FPNet heteroatom (`P, S, F, Cl, Br, I`) penalty, synthetic-only demotion, cross-molecule Rank-1 uniqueness, and strict 2D `inchikey14` deduplication.

## Kaggle Data Sources (`internet = OFF`)
- **Required:**
  1. Competition: `https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra`
  2. `https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`
  3. `https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior`
  4. `https://www.kaggle.com/datasets/ahmedberatozer/casmi26-spec-cache`
- **Recommended Enhancement Datasets (gracefully optional if omitted):**
  5. `https://www.kaggle.com/datasets/prvsiyan/coconut-casmi26-candidates` (Engine 2 COCONUT pool)
  6. `https://www.kaggle.com/datasets/ltcsmokeboi/casmi26-npx-val-250` (Engine 2 `eng_pv`/`eng_pv_fp` runtime)
  7. `https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table` (`E180X 1.1` exemption table)
  8. `https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full` (`ExtLib` GNPS, NIST-filtered)
  9. `https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized` (`ExtLib` MassBank)
  10. `https://www.kaggle.com/datasets/taeyangg4/casmi26-fr3to25-clean` (`FR 3-25` fragment re-ranker)
  11. `https://www.kaggle.com/datasets/borisbezmenov/casmi26-x21-layers` (`D-L1` molecular network)
  12. `https://www.kaggle.com/datasets/bgunshui/casmi26-scorer-v8-model`
  13. `https://www.kaggle.com/datasets/harrystalin/casmi26-scorer-own-model`
  14. `https://www.kaggle.com/datasets/ishankarnick/casmi-scorer-x1full`
  15. `https://www.kaggle.com/datasets/srinath2495/casmi26-timstof-np-model-weights`

Target Kaggle 2× T4 runtime (400 test molecules): **~2.5–3.5 hours** (`MAX_RUNTIME_S = 36000s`, peak RAM `< 16 GB`, peak VRAM `< 12 GB`).
"""


CELL1_PREFLIGHT = r"""# Use Dependency Manager if needed: rdkit==2026.3.3, lightgbm, numba
import copy
import gc
import importlib
import importlib.util
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing import Pool as MPool
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

T_NOTEBOOK_START = time.time()
STAGE_TIMINGS: Dict[str, float] = {}
MAX_RUNTIME_S = float(os.environ.get("CASMI_MAX_RUNTIME_S", 36000.0))  # 10h safety guard (< 12h Kaggle limit)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

_work_env = os.environ.get("CASMI_WORK_ROOT", "").strip()
WORK_ROOT = Path(_work_env) if _work_env else (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("./working"))
WORK_ROOT.mkdir(parents=True, exist_ok=True)
ASSET_VIEW = WORK_ROOT / "_asset_view"
ASSET_VIEW.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(WORK_ROOT / "_numba_cache")
Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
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
    roots = [Path("/kaggle/input"), Path("/kaggle/input/competitions"), Path("/kaggle/input/datasets")]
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
        whls = []
        for wd in (repro_dir / "rdkit-2026-3-3-wheel", repro_dir / "rdkit-wheels"):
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
    raise ImportError("rdkit is required and no offline wheel was found.")


local_manifest_env = os.environ.get("CASMI_LOCAL_ASSETS_JSON", "").strip()
local_paths: Dict[str, Path] = {}
if local_manifest_env and Path(local_manifest_env).is_file():
    for k, v in json.loads(Path(local_manifest_env).read_text()).items():
        if k != "has_106m_fp_shards":
            local_paths[k] = Path(v)

smoke_dir_env = os.environ.get("CASMI_SMOKE_TEST_DIR", "").strip()
comp_dir = Path(smoke_dir_env) if smoke_dir_env else _find_mount("enveda-CASMI26-molecule-id-mass-spectra", "enveda-casmi26-molecule-id-mass-spectra")

repro_dir = local_paths.get("repro_assets") or _find_mount("casmi26-attributed-v4g-reproduction-assets")
_ensure_rdkit(repro_dir)

pop_prior_real = local_paths.get("pop_prior") or _find_mount("casmi26-pubchem-popularity-prior")
spec_cache_raw = local_paths.get("spec_cache") or _find_mount("casmi26-spec-cache")
v4b_raw = local_paths.get("v4b_models") or _find_mount("casmi26-v4b-models")
v2_pool_raw = local_paths.get("v2_pool") or _find_mount("casmi26-v2-pool")
pubchem_tier_raw = local_paths.get("pubchem_tier") or _find_mount("casmi26-pubchem-tier")

# Optional enhancement datasets
coco_dir = local_paths.get("coconut_candidates") or _find_mount("coconut-casmi26-candidates")
npx_dir = local_paths.get("npx_ref") or _find_mount("casmi26-npx-val-250")
np_know_dir = local_paths.get("np_knowledge") or _find_mount("casmi26-natural-product-knowledge-table")
ext_gnps_dir = local_paths.get("extlib_gnps") or _find_mount("casmi26-extlib-gnps-full")
ext_mb_dir = local_paths.get("extlib_massbank") or _find_mount("casmi-2026-spectral-library-massbankharmonized")
fr325_dir = local_paths.get("fr3to25") or _find_mount("casmi26-fr3to25-clean")
x21_dir = local_paths.get("x21_layers") or _find_mount("casmi26-x21-layers")
scorer_v8_dir = local_paths.get("scorer_v8") or _find_mount("casmi26-scorer-v8-model")
scorer_own_dir = local_paths.get("scorer_own") or _find_mount("casmi26-scorer-own-model")
scorer_x1_dir = local_paths.get("scorer_x1full") or _find_mount("casmi-scorer-x1full")
scorer_tims_dir = local_paths.get("scorer_timstof") or _find_mount("casmi26-timstof-np-model-weights")

manifest_map: Dict[str, str] = {}
if repro_dir is not None and (repro_dir / "MANIFEST.json").is_file():
    mdata = json.loads((repro_dir / "MANIFEST.json").read_text())
    for k, v in mdata.get("files", {}).items():
        manifest_map[k] = v["path"] if (isinstance(v, dict) and "path" in v) else str(v)


def _materialize_from_repro(prefix: str, target_dir: Path) -> bool:
    if repro_dir is None:
        return False
    count = 0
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
                    _symlink_force(src_file, target_dir / src_file.relative_to(src_sub))
                    count += 1
    for k, rel_src in manifest_map.items():
        map_prefix = "iceberg/" if prefix == "casmi26-iceberg/" else prefix
        if k.startswith(map_prefix):
            src_file = repro_dir / rel_src
            if src_file.is_file():
                _symlink_force(src_file, target_dir / k[len(map_prefix):])
                count += 1
    return count > 0


if v4b_raw is not None and (v4b_raw / "ranker_v4b.pkl").is_file() and (v4b_raw / "code" / "casmi").is_dir():
    V4B_DIR = v4b_raw
else:
    V4B_DIR = ASSET_VIEW / "v4b"
    _materialize_from_repro("v4b/", V4B_DIR)

if v2_pool_raw is not None and (v2_pool_raw / "pool_fp.npy").is_file():
    V2_POOL_DIR = v2_pool_raw
elif repro_dir is not None and (repro_dir / "casmi26-v2-pool" / "pool_fp.npy").is_file():
    V2_POOL_DIR = repro_dir / "casmi26-v2-pool"
else:
    V2_POOL_DIR = ASSET_VIEW / "v2_pool"
    _materialize_from_repro("v2_pool/", V2_POOL_DIR)

if pubchem_tier_raw is not None and (pubchem_tier_raw / "pc_mass.npy").is_file():
    PUBCHEM_TIER_DIR = pubchem_tier_raw
elif pop_prior_real is not None and (pop_prior_real / "casmi26-pubchem-tier" / "pc_mass.npy").is_file():
    PUBCHEM_TIER_DIR = pop_prior_real / "casmi26-pubchem-tier"
else:
    PUBCHEM_TIER_DIR = ASSET_VIEW / "pubchem_tier"
    _materialize_from_repro("pubchem_tier/", PUBCHEM_TIER_DIR)

if repro_dir is not None and (repro_dir / "casmi26-iceberg" / "shim").is_dir():
    SIM_ASSETS_DIR = repro_dir
else:
    SIM_ASSETS_DIR = ASSET_VIEW / "sim_assets"
    if repro_dir is not None and (repro_dir / "casmi26-glacier").is_dir():
        _symlink_force(repro_dir / "casmi26-glacier", SIM_ASSETS_DIR / "casmi26-glacier")
    _materialize_from_repro("casmi26-iceberg/", SIM_ASSETS_DIR / "casmi26-iceberg")

SPEC_CACHE_DIR = None
if spec_cache_raw is not None:
    if (spec_cache_raw / "cache" / "spec_meta.parquet").is_file():
        SPEC_CACHE_DIR = spec_cache_raw / "cache"
    elif (spec_cache_raw / "spec_meta.parquet").is_file():
        SPEC_CACHE_DIR = spec_cache_raw

UNIFIED_WORK = ASSET_VIEW / "unified_work"
UNIFIED_WORK.mkdir(parents=True, exist_ok=True)
if SPEC_CACHE_DIR is not None:
    for f in SPEC_CACHE_DIR.iterdir():
        _symlink_force(f, UNIFIED_WORK / f.name)
if V2_POOL_DIR.is_dir():
    for f in V2_POOL_DIR.iterdir():
        _symlink_force(f, UNIFIED_WORK / f.name)

POP_VIEW_DIR = ASSET_VIEW / "pop_prior_view"
POP_VIEW_DIR.mkdir(parents=True, exist_ok=True)
if pop_prior_real is not None and pop_prior_real.is_dir():
    for f in pop_prior_real.iterdir():
        if f.name != "casmi26-pubchem-tier":
            _symlink_force(f, POP_VIEW_DIR / f.name)
    if PUBCHEM_TIER_DIR.is_dir():
        _symlink_force(PUBCHEM_TIER_DIR, POP_VIEW_DIR / "casmi26-pubchem-tier")
FP_INDEX_DIR = pop_prior_real.resolve() if (pop_prior_real is not None and (pop_prior_real / "fingerprints-000.bin").is_file()) else None

# Resolve Engine-2 subpaths inside repro_assets
E2_FP_MODELS = local_paths.get("e2_fp_models") or (repro_dir / "casmi26-fp-models-v2" if repro_dir else None)
E2_RANK_TRAIN = local_paths.get("e2_rank_train") or (repro_dir / "casmi26-ranker-features" if repro_dir else None)
E2_SIM_ROWS = local_paths.get("e2_sim_rows") or (repro_dir / "casmi26-simulated-ranker-rows" if repro_dir else None)
E2_BIO_DIR = local_paths.get("bio_structures") or (repro_dir / "casmi-chebi-lmsd-structures" if repro_dir else None)
E2_PCL_DIR = local_paths.get("pubchemlite") or (repro_dir / "casmi26-pubchemlite-cc0-candidate-fingerprints" if repro_dir else None)

HAS_ENGINE2 = all([
    coco_dir is not None and (coco_dir / "coco_fp.npy").is_file(),
    npx_dir is not None and (npx_dir / "eng_pv.py").is_file(),
    E2_FP_MODELS is not None and (E2_FP_MODELS / "fp_single_s2.pt").is_file(),
    E2_RANK_TRAIN is not None and (E2_RANK_TRAIN / "rank_train.npz").is_file(),
    E2_SIM_ROWS is not None and (E2_SIM_ROWS / "sim_rank_rows_fppair.npz").is_file(),
    E2_BIO_DIR is not None and (E2_BIO_DIR / "bio_fp.npy").is_file(),
    E2_PCL_DIR is not None and (E2_PCL_DIR / "pubchemlite_fp.npy").is_file(),
])
HAS_EXTLIB = (ext_gnps_dir is not None and (ext_gnps_dir / "ext_meta.parquet").is_file()) or (ext_mb_dir is not None and (ext_mb_dir / "spectra.parquet").is_file())
HAS_FR325 = fr325_dir is not None and (fr325_dir / "fr_model.pt").is_file()
HAS_DL1 = x21_dir is not None and (x21_dir / "x21_nnet_dl1.py").is_file()

TEST_PARQUET = (comp_dir / "test.parquet") if comp_dir else None
SAMPLE_SUB = (comp_dir / "sample_submission.csv") if comp_dir else None

checks = [
    ("REQUIRED: competition test.parquet", TEST_PARQUET is not None and TEST_PARQUET.is_file(), TEST_PARQUET, "competitions/enveda-CASMI26-molecule-id-mass-spectra"),
    ("REQUIRED: competition sample_submission.csv", SAMPLE_SUB is not None and SAMPLE_SUB.is_file(), SAMPLE_SUB, "competitions/enveda-CASMI26-molecule-id-mass-spectra"),
    ("REQUIRED: v4b Trio + ranker_v4b", (V4B_DIR / "fe_A.pt").is_file() and (V4B_DIR / "ranker_v4b.pkl").is_file(), V4B_DIR, "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"),
    ("REQUIRED: unified_work (pool + spec_cache)", (UNIFIED_WORK / "pool_fp.npy").is_file() and (UNIFIED_WORK / "spec_meta.parquet").is_file(), UNIFIED_WORK, "ahmedberatozer/casmi26-spec-cache"),
    ("REQUIRED: pop_prior_view", (POP_VIEW_DIR / "casmi26-pubchem-tier" / "pc_mass.npy").is_file() and (POP_VIEW_DIR / "pool_lsid.npy").is_file(), POP_VIEW_DIR, "dmitriigluzdov/casmi26-pubchem-popularity-prior"),
    ("REQUIRED: GLACIER + ICEBERG simulators", (SIM_ASSETS_DIR / "casmi26-glacier" / "gl_fuse.py").is_file() and (SIM_ASSETS_DIR / "casmi26-iceberg" / "fuse.py").is_file(), SIM_ASSETS_DIR, "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"),
    ("OPTIONAL: 106M PubChem .bin shards", FP_INDEX_DIR is not None, FP_INDEX_DIR or "ECFP4+Pop fallback", "dmitriigluzdov/casmi26-pubchem-popularity-prior"),
    ("OPTIONAL: Engine 2 (B4+ & pv/ours rankers)", HAS_ENGINE2, coco_dir if HAS_ENGINE2 else "SKIPPED", "prvsiyan/coconut-casmi26-candidates + ltcsmokeboi/casmi26-npx-val-250"),
    ("OPTIONAL: ExtLib GNPS (NIST-free)", ext_gnps_dir is not None and (ext_gnps_dir / "ext_meta.parquet").is_file(), ext_gnps_dir, "taeyangg4/casmi26-extlib-gnps-full"),
    ("OPTIONAL: ExtLib MassBank harmonized", ext_mb_dir is not None and (ext_mb_dir / "spectra.parquet").is_file(), ext_mb_dir, "samartalwar/casmi-2026-spectral-library-massbankharmonized"),
    ("OPTIONAL: Cross-Modal Scorer v8", scorer_v8_dir is not None and (scorer_v8_dir / "final_model.pt").is_file(), scorer_v8_dir, "bgunshui/casmi26-scorer-v8-model"),
    ("OPTIONAL: Cross-Modal Scorer own", scorer_own_dir is not None and (scorer_own_dir / "final_model.pt").is_file(), scorer_own_dir, "harrystalin/casmi26-scorer-own-model"),
    ("OPTIONAL: Cross-Modal Scorer x1full", scorer_x1_dir is not None and (scorer_x1_dir / "final_model.pt").is_file(), scorer_x1_dir, "ishankarnick/casmi-scorer-x1full"),
    ("OPTIONAL: Cross-Modal Scorer timstof", scorer_tims_dir is not None and (scorer_tims_dir / "final_model.pt").is_file(), scorer_tims_dir, "srinath2495/casmi26-timstof-np-model-weights"),
    ("OPTIONAL: D-L1 Molecular Network", HAS_DL1, x21_dir, "borisbezmenov/casmi26-x21-layers"),
    ("OPTIONAL: FR 3-25 Fragment Re-Ranker", HAS_FR325, fr325_dir, "taeyangg4/casmi26-fr3to25-clean"),
    ("OPTIONAL: NP Knowledge Table (E180X)", np_know_dir is not None and (np_know_dir / "natural_products.parquet").is_file(), np_know_dir, "dmitriigluzdov/casmi26-natural-product-knowledge-table"),
]

print("\n=== PRE-FLIGHT DATA SOURCE VERIFICATION ===")
missing_req = []
for name, ok, path, slug in checks:
    status = "FOUND" if ok else "MISSING"
    print(f"  [{status:7s}] {name:46s} | {slug:62s} -> {path}")
    if name.startswith("REQUIRED") and not ok:
        missing_req.append(f"{name} (https://www.kaggle.com/{slug})")

if missing_req:
    raise FileNotFoundError("Missing required CASMI26 data sources:\n  " + "\n  ".join(missing_req))

for p_ins in (str((V4B_DIR / "code" / "fe_v4").resolve()), str((V4B_DIR / "code").resolve())):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)
STAGE_TIMINGS["preflight"] = round(time.time() - T_NOTEBOOK_START, 2)
print(f"Pre-flight verification PASSED in {STAGE_TIMINGS['preflight']:.1f}s\n")
"""


CELL2_STAGE1 = r"""# Stage 1: Engine 1 (A+B+D Trio -> V1FE + ranker_v4b) + 106M PubChem (Bug #1/#2/#3 Fixed)
from casmi import chem, engine as engmod, library as libmod, pool as poolmod, ranker as rankmod
from fe_v4 import ctxlib, hooks_v1, v1engine

t_stage1 = time.time()


@dataclass
class PriorConfig:
    lam_pop: float = 0.25
    w_lsid: float = 1.0
    w_lpmid: float = 1.0
    w_np: float = 1.0
    w_lotus: float = 0.5
    w_lsyn: float = 0.5
    w_bio_src: float = 0.0


@dataclass
class MergeConfig:
    lib_tau: float = 0.90
    rel_th: float = 150.0
    s_promo: float = 5.5
    pop_promo: float = 4.0
    s_early: float = 4.5
    agg_slots: Tuple[int, ...] = (2, 4, 6, 8, 10)
    gentle_slots: Tuple[int, ...] = (4, 8, 12, 16, 20, 24)
    max_k: int = 45


PRIOR_CFG = PriorConfig()
MERGE_CFG = MergeConfig()
MU_POOL_POP = 0.15
TOP_N_MAIN = 45
TOP_K_PUBCHEM = 45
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


def _score_key_cached(smi: str) -> str:
    k = _SK_CACHE.get(smi)
    if k is None:
        k = chem.score_key(str(smi)) or ""
        _SK_CACHE[smi] = k
    return k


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
    def __init__(self, nbits: int = 10226) -> None:
        self.nbits = nbits
        self._zs = self._els = self._zm = self._elm = None
        self._call_idx = 0

    def set_query(self, zs: np.ndarray, els: np.ndarray, zm: np.ndarray, elm: np.ndarray) -> None:
        self._zs, self._els, self._zm, self._elm = zs, els, zm, elm
        self._call_idx = 0

    def logits_el(self, items: Sequence[dict], bs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        if not items:
            self._call_idx += 1
            return np.zeros((0, self.nbits), np.float32), np.zeros((0, 10), np.float32)
        idx = self._call_idx
        self._call_idx += 1
        if idx == 0:
            return self._zs, self._els
        if idx == 1:
            return self._zm, self._elm
        raise RuntimeError(f"LookupBank unexpected call index {idx}")


def clean_query_spectra(spectra: List[dict], max_spectra: int = 16) -> List[dict]:
    from casmi.spectra import clean_peaks

    out = []
    for s in spectra[:max_spectra]:
        m, v = clean_peaks(np.asarray(s["mz"], np.float64), np.asarray(s["it"], np.float64), float(s["prec"]), 0.001, 512, 2.0)
        d = dict(s)
        d["mz"], d["it"] = m, v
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
    all_s, all_m, s_spans, m_spans, m_modes_list = [], [], [], [], []
    for raw_specs in queries_spectra:
        prep = clean_query_spectra(raw_specs, max_spectra=max_spectra)
        items_s, items_m = v1engine.v6_items(prep)
        s0 = len(all_s); all_s.extend(items_s); s_spans.append((s0, len(all_s)))
        m0 = len(all_m); all_m.extend(items_m); m_spans.append((m0, len(all_m)))
        m_modes_list.append(np.array([it["mode"] for it in items_m], dtype=np.float32))

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu >= 1 else ["cpu"]
    per_model = {}
    if len(devs) >= 2:
        def _run_gpu1():
            return [
                _run_fp_model_on_device(v4b_dir / "fe_A.pt", "A", all_s, all_m, devs[1]),
                _run_fp_model_on_device(v4b_dir / "fe_B.pt", "B", all_s, all_m, devs[1]),
            ]
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_d = ex.submit(_run_fp_model_on_device, v4b_dir / "fe_D.pt", "D", all_s, all_m, devs[0], 96)
            fut_ab = ex.submit(_run_gpu1)
            tag_d, res_d = fut_d.result()
            per_model[tag_d] = res_d
            for tag, res in fut_ab.result():
                per_model[tag] = res
    else:
        for nm in ("A", "B", "D"):
            tag, res = _run_fp_model_on_device(v4b_dir / f"fe_{nm}.pt", nm, all_s, all_m, devs[0], 96)
            per_model[tag] = res
    return dict(per_model=per_model, s_spans=s_spans, m_spans=m_spans, m_modes=m_modes_list)


def assemble_query_model_views(preds: dict, qi: int) -> dict:
    s0, s1 = preds["s_spans"][qi]
    m0, m1 = preds["m_spans"][qi]
    return dict(
        z_s=np.stack([preds["per_model"][nm][0][s0:s1] for nm in ("A", "B", "D")], axis=0).astype(np.float32),
        el_s=np.stack([preds["per_model"][nm][1][s0:s1] for nm in ("A", "B", "D")], axis=0).astype(np.float32),
        z_m=np.stack([preds["per_model"][nm][2][m0:m1] for nm in ("A", "B", "D")], axis=0).astype(np.float32),
        el_m=np.stack([preds["per_model"][nm][3][m0:m1] for nm in ("A", "B", "D")], axis=0).astype(np.float32),
        m_modes=preds["m_modes"][qi],
        eb_zs=np.mean([preds["per_model"][nm][0][s0:s1] for nm in ("A", "B")], axis=0).astype(np.float32),
        eb_els=np.mean([preds["per_model"][nm][1][s0:s1] for nm in ("A", "B")], axis=0).astype(np.float32),
        eb_zm=np.mean([preds["per_model"][nm][2][m0:m1] for nm in ("A", "B")], axis=0).astype(np.float32),
        eb_elm=np.mean([preds["per_model"][nm][3][m0:m1] for nm in ("A", "B")], axis=0).astype(np.float32),
    )


def query_logit_trio(preds: dict, qi: int) -> np.ndarray:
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

    def retrieve_and_rank(self, target_mass: float, z_vec: np.ndarray, prior_cfg: PriorConfig, top_k: int = 45) -> dict:
        empty = dict(smiles=[], keys=[], formulas=[], scores=[], fz_top=None, top_sc=None, top_pop=0.0, n_win=0)
        if not np.isfinite(target_mass) or target_mass <= 0 or len(z_vec) != self.nbits:
            return empty
        fields = ("lsid", "lpmid", "np", "lotus_refs", "lsynonyms", "src_mask", "ik14")
        hits = self.view.window(target_mass, ppm=10.0, fields=fields, smiles=True)
        if len(hits["mass"]) == 0:
            hits = self.view.window(target_mass, ppm=25.0, fields=fields, smiles=True)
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
            formulas = np.empty(n_win, dtype=object); formulas[:] = ""
            if tier_mask.any():
                tier_rows = source_row[tier_mask]
                tier_fz = np.empty(len(tier_rows), dtype=np.float32)
                tier_fm: List[str] = []
                for s in range(0, len(tier_rows), 16384):
                    e = min(s + 16384, len(tier_rows))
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
            if len(ok_idx) > 5000:
                top_fz = ok_idx[np.argpartition(-fz[ok_idx], 4999)[:5000]]
                k_pop = min(200, len(ok_idx))
                top_pop = ok_idx[np.argpartition(-pop_raw[ok_idx], k_pop - 1)[:k_pop]]
                short = np.union1d(top_fz, top_pop)
            else:
                short = ok_idx
            fz_short, form_short = fz[short], formulas[short]
        else:
            if n_win > 3000:
                pop_idx = np.argpartition(-pop_raw, 999)[:1000]
                rem_mask = np.ones(n_win, dtype=bool); rem_mask[pop_idx] = False
                rem_idx = np.flatnonzero(rem_mask)
                samp = np.random.default_rng(42).choice(rem_idx, size=min(2000, len(rem_idx)), replace=False) if len(rem_idx) else np.empty(0, dtype=np.int64)
                scan_idx = np.concatenate([pop_idx, samp])
            else:
                scan_idx = np.arange(n_win, dtype=np.int64)
            sc_ecfp4, ok_scan = self._ecfp4_partial_scores([smiles_arr[i] for i in scan_idx], z_vec[self.sel_ecfp4])
            vp = np.flatnonzero(ok_scan)
            if len(vp) == 0:
                return empty
            top_e = vp[np.argpartition(-sc_ecfp4[vp], min(400, len(vp)) - 1)[: min(400, len(vp))]]
            top_p = vp[np.argpartition(-pop_raw[scan_idx[vp]], min(200, len(vp)) - 1)[: min(200, len(vp))]]
            short_cand = scan_idx[np.union1d(top_e, top_p)]
            valid_s, fps_l, forms_l = [], [], []
            for idx in short_cand:
                s = str(smiles_arr[idx])
                rfp = chem.raw_fingerprint(s); p = chem.mol_props(s)
                if rfp is not None and p is not None:
                    valid_s.append(idx); fps_l.append(rfp[self.bits].astype(np.uint8)); forms_l.append(p[0])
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
            ik, smi = str(ik_ok[j]), str(smi_ok[j])
            sk = _score_key_cached(smi) or ik
            if not sk or sk in seen or sk in self.pool_keys or ik in self.pool_keys:
                continue
            seen.add(sk)
            if top_sc is None:
                top_sc, top_pop = float(sc[j]), float(pop_ok[j])
            if fz_top is None or float(f[j]) > fz_top:
                fz_top = float(f[j])
            out_smi.append(smi); out_keys.append(sk); out_form.append(str(fm_ok[j])); out_sc.append(float(sc[j]))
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


# Parse test.parquet & sample_submission.csv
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
        masses = [float(s["prec"] - s["mode"] * 1.007276) for s in specs if s["prec"] > 2.0]
    queries.append(dict(mid=mid, target=float(np.median(masses)) if masses else 0.0, spectra=specs))

fp_preds = batch_predict_fp_trio([q["spectra"] for q in queries], V4B_DIR, max_spectra=16)
# Save FPNet-A predicted element counts (C, H, N, O, P, S, F, Cl, Br, I) for Stage 8 Formula Guard
el_pred_by_mid: Dict[str, np.ndarray] = {}
_, els_A, _, elm_A = fp_preds["per_model"]["A"]
for qi, q in enumerate(queries):
    s0, s1 = fp_preds["s_spans"][qi]
    m0, m1 = fp_preds["m_spans"][qi]
    vs = els_A[s0:s1].mean(0) if s1 > s0 else np.zeros(10, np.float32)
    vm = elm_A[m0:m1].mean(0) if m1 > m0 else vs
    el_pred_by_mid[q["mid"]] = np.clip(np.exp(0.5 * (vs + vm)) - 1.0, 0.0, 60.0).astype(np.float32)

P = poolmod.Pool(str(UNIFIED_WORK), load_frag=True, verbose=False)
L = libmod.Library(str(UNIFIED_WORK), verbose=False)
train_fp = np.load(UNIFIED_WORK / "train_fp_sel.npy", mmap_mode="r")
rk = rankmod.RankerBag.load(str(V4B_DIR / "ranker_v4b.pkl"))
pool_pop = {
    k: np.load(POP_VIEW_DIR / f"pool_{k}.npy", mmap_mode="r")
    for k in ("lsid", "lpmid", "np", "lotus_refs", "lsynonyms", "src_mask")
}
pool_pop_cfg = PriorConfig(lam_pop=MU_POOL_POP, w_np=0.0, w_lotus=0.0)
lookup = LookupBank(nbits=P.nbits)
E1 = engmod.Engine(L, P, train_fp, engmod.EngineCfg(generate=True), bank=lookup, verbose=False)
fams = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]
V = v1engine.V1FE.__new__(v1engine.V1FE)
V.E = E1; hooks_v1.install(E1); V.banks = []; V.res = ctxlib.resources_from_engine(E1)
V.families = list(fams); V.mods = {f: importlib.import_module(f"fams.{f}") for f in fams}
for m in V.mods.values():
    if hasattr(m, "prepare"):
        m.prepare(V.res)
V.names = None
from casmi.engine import FEATURES as F1

pc_chan = PubChemChannel(POP_VIEW_DIR, P.bits, set(P.key), fp_index_dir=FP_INDEX_DIR, device="cuda" if torch.cuda.is_available() else "cpu")
pool_base_prior = pool_pop["lsid"].astype(np.float32) + pool_pop["lpmid"].astype(np.float32)
FALLBACK_POOL_SMILES = [str(P.smiles[i]) for i in np.argsort(-pool_base_prior)[:50]]

e1_lists_by_mid: Dict[str, List[dict]] = {}
lib_max_by_mid: Dict[str, float] = {}
gen_keys_by_mid: Dict[str, Set[str]] = {}
for qi, q in enumerate(queries):
    mid, specs, target = q["mid"], q["spectra"], q["target"]
    if not specs or target <= 0:
        e1_lists_by_mid[mid] = []; lib_max_by_mid[mid] = 0.0; gen_keys_by_mid[mid] = set()
        continue
    qv = assemble_query_model_views(fp_preds, qi)
    lookup.set_query(qv["eb_zs"], qv["eb_els"], qv["eb_zm"], qv["eb_elm"])
    V.model_views = lambda prep, _qv=qv: (_qv["z_s"], _qv["el_s"], _qv["z_m"], _qv["el_m"], _qv["m_modes"])
    hooks_v1.reset(E1)
    C, X, info = E1.run(specs, target)
    lib_max = float(info.get("lib_max", 0.0))
    lib_max_by_mid[mid] = lib_max
    z_trio = query_logit_trio(fp_preds, qi)
    main_items: List[dict] = []
    best_pool_fz = -np.inf
    gen_ks: Set[str] = set()
    if len(C.pid) > 0:
        rec, prep = V.context(specs, target, C, X)
        F, names = V.features(V.view(rec, prep, target, C, X, list(F1)))
        pos_map = {n: i for i, n in enumerate(list(F1) + list(names))}
        XF = np.ascontiguousarray(np.concatenate([X, F], axis=1)[:, [pos_map[n] for n in rk.features]], dtype=np.float32)
        rk_scores = rk.predict(XF).astype(np.float64)
        order = np.argsort(-rk_scores, kind="stable")
        seen_k, idx_sel = set(), []
        for idx in order:
            k = str(C.key[idx])
            if k not in seen_k:
                seen_k.add(k); idx_sel.append(idx)
            if len(idx_sel) >= TOP_N_MAIN:
                break
        idx_arr = np.asarray(idx_sel, dtype=np.int64)
        z_main = _z_arr(rk_scores[idx_arr])
        pids = C.pid[idx_arr]
        is_gen = pids < 0
        gen_ks = {str(C.key[idx_arr[j]]) for j in range(len(idx_arr)) if is_gen[j]}
        pos_pids = np.maximum(pids, 0)
        pvec = compute_prior_vector(
            pool_pop["lsid"][pos_pids], pool_pop["lpmid"][pos_pids], pool_pop["np"][pos_pids],
            pool_pop["lotus_refs"][pos_pids], pool_pop["lsynonyms"][pos_pids], pool_pop["src_mask"][pos_pids], pool_pop_cfg,
        )
        pvec[is_gen] = 0.0
        # Bug #2 Fix: lock pool_pop bonus on library hits (lib_max >= 0.90)
        mu = 0.0 if lib_max >= MERGE_CFG.lib_tau else MU_POOL_POP
        final_main = z_main + mu * pvec
        new_ord = np.argsort(-final_main, kind="stable")
        for i_row, fsc in zip(idx_arr[new_ord], final_main[new_ord]):
            main_items.append(dict(
                smiles=str(C.smiles[i_row]), key=str(C.key[i_row]), formula=str(C.formula[i_row]),
                score=float(fsc), source="gen" if C.pid[i_row] < 0 else "pool",
            ))
        if len(z_trio) == P.nbits:
            p_pids = C.pid[C.pid >= 0]
            g_mask = C.pid < 0
            fz_vals = []
            if len(p_pids):
                fz_vals.append(float(np.max(P.fps(p_pids).astype(np.float32) @ z_trio)))
            if g_mask.any() and hasattr(C, "fp") and C.fp is not None:
                fz_vals.append(float(np.max(C.fp[g_mask].astype(np.float32) @ z_trio)))
            if fz_vals:
                best_pool_fz = max(fz_vals)
    gen_keys_by_mid[mid] = gen_ks
    if lib_max >= MERGE_CFG.lib_tau or len(z_trio) != P.nbits:
        e1_lists_by_mid[mid] = main_items[: MERGE_CFG.max_k]
    else:
        pc_res = pc_chan.retrieve_and_rank(target, z_trio, prior_cfg=PRIOR_CFG, top_k=TOP_K_PUBCHEM)
        e1_lists_by_mid[mid] = merge_main_and_pubchem(main_items, pc_res, lib_max, best_pool_fz, cfg=MERGE_CFG)
    if (qi + 1) % 50 == 0 or (qi + 1) == len(queries):
        print(f"  [Stage 1] {qi + 1}/{len(queries)} queries ({time.time() - t_stage1:.1f}s)", flush=True)

STAGE_TIMINGS["stage1_e1_pubchem"] = round(time.time() - t_stage1, 2)
print(f"[Stage 1] Done in {STAGE_TIMINGS['stage1_e1_pubchem']:.1f}s", flush=True)
del P, L, train_fp, rk, pool_pop, V, E1, lookup, pc_chan, fp_preds
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""


CELL3_STAGE2_E2 = r"""# Stage 2: Engine 2 (B4+ COCONUT + ChEBI/LMSD + PubChemLite CC0 + Train -> pv/ours Rankers)
e2_lists_by_mid: Dict[str, List[dict]] = {}
e2_top_pv_by_mid: Dict[str, float] = {}

if HAS_ENGINE2 and (time.time() - T_NOTEBOOK_START) < (MAX_RUNTIME_S - 3600.0):
    t_e2 = time.time()
    from sklearn.ensemble import HistGradientBoostingClassifier

    e2_code_dir = ASSET_VIEW / "e2_code"
    e2_code_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("eng_pv.py", "eng_pv_fp.py"):
        shutil.copyfile(npx_dir / fn, e2_code_dir / fn)
    if str(e2_code_dir) not in sys.path:
        sys.path.insert(0, str(e2_code_dir))
    import eng_pv as pv
    import eng_pv_fp as pv_fp
    n_workers = min(4, os.cpu_count() or 2)

    # 1. Dual-GPU FP inference for pv (fp_single_s2 + fp_merged_m1) & ours (ours_16k + ours_26k)
    dev0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev1 = "cuda:1" if torch.cuda.device_count() > 1 else dev0

    @torch.no_grad()
    def _run_e2_fp_pair(single_path: Path, merged_path: Path, device: str, batch_size: int = 128) -> List[Optional[np.ndarray]]:
        single_nets, _, _ = pv_fp.load_fp_models([str(single_path)], device)
        _, merged_nets, _ = pv_fp.load_fp_models([str(merged_path)], device)
        net_s, net_m = single_nets[0], merged_nets[0]
        s_P, s_prec, s_ad, s_ins, s_ce, s_mode, s_spans = [], [], [], [], [], [], []
        m_P, m_prec, m_ad, m_ins, m_ce, m_mode, m_idx = [], [], [], [], [], [], []
        for qi, q in enumerate(queries):
            s0 = len(s_P); clean_sp = []; precs, ads, inss, modes = [], [], [], []
            for s in q["spectra"][:16]:
                mz_a, it_a = np.asarray(s["mz"], np.float32), np.asarray(s["it"], np.float32)
                prec = float(s["prec"]); kp = mz_a <= prec + 2.0; mz_a, it_a = mz_a[kp], it_a[kp]
                mx = float(it_a.max()) if len(it_a) else 0.0; it_a = (it_a / mx) if mx > 0 else it_a
                clean_sp.append((mz_a, it_a)); pm, pi = pv_fp.prep_peaks(mz_a, it_a, prec)
                ad_s, in_s = str(s.get("adduct") or "<unk>"), str(s.get("instrument") or "QTOF")
                ce_v = float(s.get("ce")) if (s.get("ce") is not None and np.isfinite(float(s.get("ce")))) else 25.0
                md_v = float(s["mode"]); precs.append(prec); ads.append(ad_s); inss.append(in_s); modes.append(md_v)
                if len(pm):
                    s_P.append((pm, pi)); s_prec.append(prec); s_ad.append(pv_fp.ADDUCT_IX.get(ad_s, pv_fp.ADDUCT_IX["<unk>"]))
                    s_ins.append(pv_fp.instr_family(in_s)); s_ce.append(ce_v); s_mode.append(md_v)
            s_spans.append((s0, len(s_P)))
            if clean_sp:
                mm, mi = pv_fp.merge_peaks(clean_sp); pm_med = float(np.median(precs)); mp_m, mp_i = pv_fp.prep_peaks(mm, mi, pm_med)
                if len(mp_m):
                    m_P.append((mp_m, mp_i)); m_prec.append(pm_med); m_ad.append(pv_fp.ADDUCT_IX.get(ads[0], pv_fp.ADDUCT_IX["<unk>"]))
                    m_ins.append(pv_fp.instr_family(inss[0])); m_ce.append(25.0); m_mode.append(float(np.mean(modes))); m_idx.append(qi)

        def _eval_flat(net, P_l, pr_l, ad_l, in_l, ce_l, md_l):
            if not P_l: return np.zeros((0, 6930), np.float32)
            outs = []
            for s in range(0, len(P_l), batch_size):
                e = min(s + batch_size, len(P_l)); sub = P_l[s:e]; B = len(sub); N = max(len(a) for a, _ in sub)
                mz_b, it_b, pad_b = np.zeros((B, N), np.float32), np.zeros((B, N), np.float32), np.ones((B, N), bool)
                for i, (a, b) in enumerate(sub): mz_b[i, :len(a)] = a; it_b[i, :len(b)] = b; pad_b[i, :len(a)] = False
                outs.append(net(
                    torch.as_tensor(mz_b, device=device), torch.as_tensor(it_b, device=device), torch.as_tensor(pad_b, device=device),
                    torch.as_tensor(np.asarray(pr_l[s:e], np.float32), device=device), torch.as_tensor(np.asarray(ad_l[s:e], np.int64), device=device),
                    torch.as_tensor(np.asarray(in_l[s:e], np.int64), device=device), torch.as_tensor(np.asarray(ce_l[s:e], np.float32), device=device),
                    torch.as_tensor(np.asarray(md_l[s:e], np.float32), device=device),
                ).float().cpu().numpy())
            return np.concatenate(outs, axis=0)

        zs_f, zm_f = _eval_flat(net_s, s_P, s_prec, s_ad, s_ins, s_ce, s_mode), _eval_flat(net_m, m_P, m_prec, m_ad, m_ins, m_ce, m_mode)
        m_map = {qi: r for r, qi in enumerate(m_idx)}
        out = [np.mean(([zs_f[a:b].mean(0)] if b > a else []) + ([zm_f[m_map[qi]]] if qi in m_map else []), axis=0).astype(np.float32) if (b > a or qi in m_map) else None for qi, (a, b) in enumerate(s_spans)]
        del net_s, net_m
        if device.startswith("cuda"): torch.cuda.empty_cache()
        return out

    pv_s, pv_m = E2_FP_MODELS / "fp_single_s2.pt", E2_FP_MODELS / "fp_merged_m1.pt"
    my_s, my_m = E2_SIM_ROWS / "ours_fpnet_single_16k.pt", E2_SIM_ROWS / "ours_fpnet_merged_26k.pt"
    if dev1 != dev0:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_pv = ex.submit(_run_e2_fp_pair, pv_s, pv_m, dev0)
            f_my = ex.submit(_run_e2_fp_pair, my_s, my_m, dev1)
            e2_z_pv, e2_z_ours = f_pv.result(), f_my.result()
    else:
        e2_z_pv = _run_e2_fp_pair(pv_s, pv_m, dev0)
        e2_z_ours = _run_e2_fp_pair(my_s, my_m, dev0)
    print(f"  [Engine 2] FP inference finished in {time.time() - t_e2:.1f}s", flush=True)

    # 2. Fit offline HistGradientBoosting rankers (8 pv + 12 ours with use_fp=True)
    t_rk = time.time()
    gbm_cfg = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)
    d_pv = np.load(E2_RANK_TRAIN / "rank_train.npz")
    pv_rankers = [
        HistGradientBoostingClassifier(random_state=sd, **gbm_cfg).fit(d_pv["X"], d_pv["Y"], sample_weight=np.where(d_pv["M"] == 0, w1, 1.0 - w1))
        for w1 in (0.30, 0.60) for sd in (0, 1, 2, 3)
    ]
    del d_pv
    d_my = np.load(E2_SIM_ROWS / "sim_rank_rows_fppair.npz", allow_pickle=True)
    ours_rankers = [
        HistGradientBoostingClassifier(random_state=sd, **gbm_cfg).fit(d_my["X"], d_my["Y"], sample_weight=np.where(d_my["S"] == 0, wA, 1.0 - wA))
        for wA in (0.35, 0.55) for sd in (0, 1, 2, 3, 4, 5)
    ]
    del d_my
    print(f"  [Engine 2] Fitted {len(pv_rankers)} pv + {len(ours_rankers)} ours GBMs in {time.time() - t_rk:.1f}s", flush=True)

    # 3. Load Library & Build B4+ Pool (COCONUT + Bio + PubChemLite + Train)
    off = np.load(UNIFIED_WORK / "spec_off.npy")
    mz = np.load(UNIFIED_WORK / "spec_mz.npy")
    it = np.load(UNIFIED_WORK / "spec_it.npy")
    meta = pd.read_parquet(UNIFIED_WORK / "spec_meta.parquet", columns=["precursor_mz", "nm", "mode", "instr", "sid", "lib", "n_clean"])
    st = pd.read_parquet(UNIFIED_WORK / "train_structs.parquet")
    e2_L = dict(
        off=off.astype(np.int64), mz=mz.astype(np.float32), it=it.astype(np.float32),
        prec=meta["precursor_mz"].to_numpy(np.float64),
        nm=meta["nm"].to_numpy(np.float64), pol=meta["mode"].to_numpy(np.int8),
        tims=(meta["instr"].to_numpy(np.int8) == 0), sid=meta["sid"].to_numpy(np.int64),
        lib=meta["lib"].to_numpy(np.int16), n_clean=meta["n_clean"].to_numpy(np.int32),
    )
    del off, mz, it, meta

    e2_bits = np.load(coco_dir / "fp_bits.npy")
    cm = pickle.load(open(coco_dir / "coco_meta.pkl", "rb"))
    co_fp, co_mass = np.load(coco_dir / "coco_fp.npy"), np.load(coco_dir / "coco_mass.npy")
    co_keys, co_smi = np.asarray(cm["keys"], object), np.asarray(cm["smiles"], object)
    seen_e2: Set[str] = {str(k) for k in co_keys}

    bm = pickle.load(open(E2_BIO_DIR / "bio_meta.pkl", "rb"))
    bkeys = np.asarray(bm["keys"], object)
    bnew = np.array([str(k) not in seen_e2 for k in bkeys], bool); seen_e2.update(str(k) for k in bkeys[bnew])
    bio_fp, bio_mass, bio_keys, bio_smi = np.load(E2_BIO_DIR / "bio_fp.npy")[bnew], np.load(E2_BIO_DIR / "bio_mass.npy")[bnew], bkeys[bnew], np.asarray(bm["smiles"], object)[bnew]

    pm = pickle.load(open(E2_PCL_DIR / "pubchemlite_meta.pkl", "rb"))
    pckeys = np.asarray(pm["keys"], object)
    pcnew = np.array([str(k) not in seen_e2 for k in pckeys], bool); seen_e2.update(str(k) for k in pckeys[pcnew])
    pcl_fp, pcl_mass, pcl_keys, pcl_smi = np.load(E2_PCL_DIR / "pubchemlite_fp.npy")[pcnew], np.load(E2_PCL_DIR / "pubchemlite_mass.npy")[pcnew], pckeys[pcnew], np.asarray(pm["smiles"], object)[pcnew]

    tr_key, tr_raw = st["key"].astype(str).to_numpy(), st["rawkey"].astype(str).to_numpy()
    tr_new = np.array([(k not in seen_e2) and (rk_s not in seen_e2) for k, rk_s in zip(tr_key, tr_raw)], bool)
    tr_mass, tr_keys, tr_rawkeys, tr_smi = st["mass"].to_numpy(np.float64)[tr_new], st["key"].astype(object).to_numpy()[tr_new], st["rawkey"].astype(object).to_numpy()[tr_new], st["smiles"].astype(object).to_numpy()[tr_new]

    pre_fp = np.vstack([co_fp, bio_fp, pcl_fp]); del co_fp, bio_fp, pcl_fp
    n_pre = len(pre_fp)
    pool_mass = np.concatenate([co_mass, bio_mass, pcl_mass, tr_mass]).astype(np.float64)
    pool_keys = np.concatenate([co_keys, bio_keys, pcl_keys, tr_keys])
    pool_raw = np.concatenate([co_keys, bio_keys, pcl_keys, tr_rawkeys])
    pool_smis = np.concatenate([co_smi, bio_smi, pcl_smi, tr_smi])
    fp_row = np.concatenate([np.arange(n_pre, dtype=np.int32), np.full(len(tr_keys), -1, dtype=np.int32)])
    good_p = np.isfinite(pool_mass)
    ord_p = np.argsort(np.where(good_p, pool_mass, 1e18), kind="mergesort")[: int(good_p.sum())]
    pool_mass, pool_keys, pool_raw, pool_smis, fp_row = pool_mass[ord_p], pool_keys[ord_p], pool_raw[ord_p], pool_smis[ord_p], fp_row[ord_p]

    k2i: Dict[str, int] = {}
    for ix, (k_s, rk_s) in enumerate(zip(pool_keys, pool_raw)):
        k2i.setdefault(str(k_s), ix); k2i.setdefault(str(rk_s), ix)
    sid_to_p = np.array([k2i.get(str(k_s), k2i.get(str(rk_s), -1)) for k_s, rk_s in zip(tr_key, tr_raw)], dtype=np.int64)

    # Index library rows & reps (`build_pol_reps=False` skips unused anapol overhead)
    e2_L["row_p"] = sid_to_p[e2_L["sid"]]
    rows_ok = np.where(np.isfinite(e2_L["nm"]) & (e2_L["row_p"] >= 0))[0]
    ord_r = np.argsort(e2_L["nm"][rows_ok], kind="mergesort")
    lib_rows, lib_nm = rows_ok[ord_r], e2_L["nm"][rows_ok[ord_r]]
    df_rep = pd.DataFrame({"row": rows_ok, "p": e2_L["row_p"][rows_ok], "npk": e2_L["n_clean"][rows_ok], "tims": e2_L["tims"][rows_ok]})
    rep = df_rep.sort_values(["p", "tims", "npk", "row"], ascending=[True, False, False, True]).drop_duplicates("p")["row"].to_numpy(np.int64)
    rep = rep[np.argsort(e2_L["nm"][rep], kind="mergesort")]
    roff, rmz, rit = pv.clean_store(rep, e2_L["off"], e2_L["mz"], e2_L["it"], pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, pv.CFG.INT_POWER, pv.CFG.ENT_WEIGHT)
    rep_p, rep_nm = e2_L["row_p"][rep], e2_L["nm"][rep]
    del df_rep, st

    # Channel extraction
    recs_e2, touched_p = [], []
    for qi, q in enumerate(queries):
        specs_pairs = [(np.asarray(s["mz"], np.float32), np.asarray(s["it"], np.float32)) for s in q["spectra"]]
        precs = np.array([float(s["prec"]) for s in q["spectra"]], np.float64)
        modes = [int(s["mode"]) for s in q["spectra"]]
        target = float(q["target"])
        Q = [pv._clean(a, b, pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, pv.CFG.INT_POWER, pv.CFG.ENT_WEIGHT) for a, b in specs_pairs]
        keep_q = [i for i, (a, _) in enumerate(Q) if len(a)]
        Q = [Q[i] for i in keep_q]; precs_q = precs[keep_q]
        if not Q or target <= 0:
            recs_e2.append(dict(qi=qi, cand=np.zeros(0, np.int64)))
            continue
        tol = target * pv.CFG.PPM_WIN / 1e6
        lo = int(np.searchsorted(lib_nm, target - tol, "left")); hi = int(np.searchsorted(lib_nm, target + tol, "right"))
        crow = lib_rows[lo:hi]
        lib_u, inv_u = np.unique(e2_L["row_p"][crow], return_inverse=True)
        M_lib = np.zeros((max(len(Q), 1), len(lib_u)), dtype=np.float32)
        MS_lib = np.zeros_like(M_lib)
        if len(crow):
            for q_ix, (qm, qp) in enumerate(Q):
                s1 = pv.search(qm, qp, crow, e2_L["off"], e2_L["mz"], e2_L["it"], pv.CFG.MZ_TOL, pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, pv.CFG.INT_POWER, pv.CFG.ENT_WEIGHT)
                np.maximum.at(M_lib[q_ix], inv_u, s1)
                sh = (float(precs_q[q_ix]) - e2_L["prec"][crow]).astype(np.float32)
                s2 = pv.search_shift_rows(qm, qp, crow, e2_L["off"], e2_L["mz"], e2_L["it"], pv.CFG.MZ_TOL, pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, pv.CFG.INT_POWER, pv.CFG.ENT_WEIGHT, sh)
                np.maximum.at(MS_lib[q_ix], inv_u, s2)
        z0 = np.zeros(0, dtype=np.float32)
        lmax = M_lib.max(0) if len(lib_u) else z0
        lmean = M_lib.mean(0) if len(lib_u) else z0
        lsh = MS_lib.max(0) if len(lib_u) else z0
        lcnt = np.bincount(inv_u, minlength=len(lib_u)).astype(np.float32)

        lo_a = int(np.searchsorted(rep_nm, target - pv.CFG.ANALOG_WIN, "left")); hi_a = int(np.searchsorted(rep_nm, target + pv.CFG.ANALOG_WIN, "right"))
        ana = []
        if hi_a > lo_a:
            asim = np.zeros(hi_a - lo_a, np.float32)
            shift = (target - rep_nm[lo_a:hi_a]).astype(np.float32)
            for qm, qp in Q:
                asim = np.maximum(asim, pv.search_shift_pre(qm, qp, lo_a, hi_a, roff, rmz, rit, pv.CFG.MZ_TOL, shift))
            pos_a = np.flatnonzero(asim > 0)
            if len(pos_a):
                agg_a = pd.DataFrame({"p": rep_p[lo_a + pos_a], "s": asim[pos_a]}).sort_values("s", ascending=False).drop_duplicates("p").head(pv.CFG.N_ANALOG)
                ana = [(int(r_a.p), float(r_a.s)) for r_a in agg_a.itertuples(index=False)]

        a_w = int(np.searchsorted(pool_mass, target * (1.0 - pv.CFG.PPM_WIN / 1e6), "left"))
        b_w = int(np.searchsorted(pool_mass, target * (1.0 + pv.CFG.PPM_WIN / 1e6), "right"))
        if b_w <= a_w:
            a_w = int(np.searchsorted(pool_mass, target * (1.0 - pv.CFG.PPM_FALLBACK / 1e6), "left"))
            b_w = int(np.searchsorted(pool_mass, target * (1.0 + pv.CFG.PPM_FALLBACK / 1e6), "right"))
        cand = np.arange(a_w, b_w, dtype=np.int64)
        pos_map = {int(x): i for i, x in enumerate(lib_u)}
        ci = np.array([pos_map.get(int(c), -1) for c in cand], np.int64); has = ci >= 0
        rec = dict(qi=qi, cand=cand, specs=specs_pairs, mode=float(np.mean(modes)), ana=ana)
        for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", lcnt)):
            v = np.zeros(len(cand), np.float32); v[has] = arr[ci[has]]; rec[nm_] = v
        recs_e2.append(rec)
        if len(cand): touched_p.append(cand)
        if ana: touched_p.append(np.array([p for p, _ in ana], np.int64))

    # Compute missing 6,930-bit FPs only for touched Train-only rows
    from rdkit import Chem as _RC, RDLogger as _RL
    from rdkit.Chem import MACCSkeys as _MK, rdFingerprintGenerator as _RFG
    _RL.DisableLog("rdApp.*")
    m2g, m3g, rkg = _RFG.GetMorganGenerator(radius=2, fpSize=4096), _RFG.GetMorganGenerator(radius=3, fpSize=4096), _RFG.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    lazy_fp: Dict[int, np.ndarray] = {}
    if touched_p:
        need_idx = np.unique(np.concatenate(touched_p))
        for p_ix in need_idx[fp_row[need_idx] < 0]:
            mol = _RC.MolFromSmiles(str(pool_smis[int(p_ix)]))
            if mol is not None:
                raw_fp = np.concatenate([m2g.GetFingerprintAsNumPy(mol), m3g.GetFingerprintAsNumPy(mol), rkg.GetFingerprintAsNumPy(mol), np.array(_MK.GenMACCSKeys(mol), np.uint8)])[e2_bits]
                lazy_fp[int(p_ix)] = np.packbits(raw_fp.astype(np.uint8))

    def _get_fp_unpacked(p_idxs: Sequence[int]) -> np.ndarray:
        if not len(p_idxs):
            return np.zeros((0, 6930), dtype=np.uint8)
        rows_u = []
        for p_ix in p_idxs:
            fr = int(fp_row[int(p_ix)])
            rows_u.append(pre_fp[fr] if fr >= 0 else lazy_fp.get(int(p_ix), np.zeros(867, np.uint8)))
        return np.unpackbits(np.stack(rows_u, axis=0), axis=1)[:, :6930]

    # MetFrag-lite fragments across unique candidates + scoring
    all_uc = np.unique(np.concatenate([r["cand"] for r in recs_e2 if len(r["cand"])])) if any(len(r["cand"]) for r in recs_e2) else np.zeros(0, np.int64)
    frag_map = {int(c): pv.frag_masses_safe(str(pool_smis[int(c)])) for c in all_uc}
    for r in recs_e2:
        qi, cand = r["qi"], r["cand"]
        mid = queries[qi]["mid"]
        if len(cand) == 0:
            e2_lists_by_mid[mid] = []; e2_top_pv_by_mid[mid] = 0.0
            continue
        peaks = [(np.asarray(m2, float), np.asarray(i2, float)) for a_, b_ in r["specs"] for m2, i2 in [pv._clean(a_, b_, pv.CFG.INT_FLOOR, pv.CFG.MAX_PEAKS, 1.0, False)]]
        F1 = np.zeros((len(cand), max(len(peaks), 1)), dtype=np.float32)
        for j, c in enumerate(cand):
            fm = frag_map[int(c)]
            for k, (x, y) in enumerate(peaks):
                F1[j, k] = pv.explain_score(fm, x, y, mode=r["mode"], tol=pv.CFG.MZ_TOL)
        frag = F1.max(1)
        cfp = _get_fp_unpacked(cand)
        afp = _get_fp_unpacked([p for p, _ in r["ana"]]) if r["ana"] else None
        asims = np.array([s for _, s in r["ana"]], dtype=np.float32)
        X_pv = pv.rank_features(cfp, r["lib"], afp, asims, e2_z_pv[qi], frag)
        sc_pv = np.mean([m.predict_proba(X_pv)[:, 1] for m in pv_rankers], axis=0).astype(np.float64)
        X_bo = pv.rank_features(cfp, r["lib"], afp, asims, e2_z_ours[qi], frag)
        cnt, lm, ls = np.log1p(r["lib_cnt"]), r["lib_mean"], r["libsh"]
        X_libx = np.column_stack([lm, pv._rank_norm(lm).astype(np.float32), lm - lm.max(), ls, pv._rank_norm(ls).astype(np.float32), ls - ls.max(), cnt, cnt - cnt.max()]).astype(np.float32)
        X_ours = np.hstack([X_bo, X_libx]).astype(np.float32)
        sc_ours = np.mean([m.predict_proba(X_ours)[:, 1] for m in ours_rankers], axis=0).astype(np.float64)
        sc_blend = 0.88 * (1.0 - pv._rank_norm(sc_pv)) + 0.12 * (1.0 - pv._rank_norm(sc_ours)) + 1e-6 * sc_pv
        e2_top_pv_by_mid[mid] = float(np.max(sc_pv))
        top_u = np.unique(np.concatenate([np.argsort(-sc_blend)[:80], np.argsort(-sc_pv)[:60], np.argsort(-sc_ours)[:60]]))
        sub_ord = top_u[np.argsort(-sc_blend[top_u], kind="stable")]
        seen_sk: Set[str] = set()
        items_out: List[dict] = []
        for idx_c, b_sc in zip(cand[sub_ord], sc_blend[sub_ord]):
            sm = str(pool_smis[int(idx_c)])
            sk = _score_key_cached(sm) or str(pool_keys[int(idx_c)])
            if not sk or sk in seen_sk:
                continue
            seen_sk.add(sk)
            pr = chem.mol_props(sm)
            items_out.append(dict(smiles=sm, key=sk, formula=pr[0] if pr is not None else "", score=float(b_sc), source="e2"))
        e2_lists_by_mid[mid] = items_out

    STAGE_TIMINGS["stage2_engine2"] = round(time.time() - t_e2, 2)
    print(f"[Stage 2] Engine 2 completed for {len(e2_lists_by_mid)} queries in {STAGE_TIMINGS['stage2_engine2']:.1f}s", flush=True)
    del e2_L, pre_fp, pool_mass, pool_keys, pool_raw, pool_smis, roff, rmz, rit, pv_rankers, ours_rankers, recs_e2, frag_map, lazy_fp
    gc.collect()
else:
    print("[Stage 2] Engine 2 skipped (optional assets missing or runtime budget tight).", flush=True)
"""


CELL4_STAGE3_FUSION = r"""# Stage 3: Adaptive-Alpha RRF Fusion + Dual-GPU Sharded GLACIER/ICEBERG + Uncovered MetFrag Fallback
t_s3 = time.time()


def rrf_fuse_lists(lists_with_weights: Sequence[Tuple[Sequence[dict], float]], k: float = 3.0, max_n: int = 60, depth_per_list: int = 40) -> List[dict]:
    scores: Dict[str, float] = {}
    best_item: Dict[str, dict] = {}
    ranks_by_src: Dict[str, List[int]] = {}
    for s_idx, (items, w) in enumerate(lists_with_weights):
        seen_s: Set[str] = set()
        dedup = []
        for it in items:
            ky = it.get("key")
            if ky and ky not in seen_s:
                seen_s.add(ky); dedup.append(it)
            if len(dedup) >= depth_per_list:
                break
        for r_idx, it in enumerate(dedup, start=1):
            ky = it["key"]
            scores[ky] = scores.get(ky, 0.0) + float(w) / (float(k) + float(r_idx))
            if ky not in best_item:
                best_item[ky] = dict(it)
                ranks_by_src[ky] = [10**6] * len(lists_with_weights)
            ranks_by_src[ky][s_idx] = r_idx
    ordered = sorted(scores.keys(), key=lambda ky: (-scores[ky], tuple(ranks_by_src[ky])))
    out = []
    for ky in ordered[:max_n]:
        it = dict(best_item[ky]); it["score"] = float(scores[ky]); out.append(it)
    return out


# Adaptive-alpha RRF (`P3-2e_adapt_e2_035_gen_a060_085`): alpha=0.85 if E1 top-3 has |gen or max(sc_pv)<0.35, else 0.60
fused_by_mid: Dict[str, List[dict]] = {}
for mid in target_mids:
    e1_its = e1_lists_by_mid.get(mid, [])
    e2_its = e2_lists_by_mid.get(mid, [])
    lmax = lib_max_by_mid.get(mid, 0.0)
    if lmax >= 0.90 or not e2_its:
        fused_by_mid[mid] = list(e1_its[:60])
    else:
        has_gen3 = any(it["key"] in gen_keys_by_mid.get(mid, set()) for it in e1_its[:3])
        low_e2 = e2_top_pv_by_mid.get(mid, 1.0) < 0.35
        alpha = 0.85 if (has_gen3 or low_e2) else 0.60
        fused_by_mid[mid] = rrf_fuse_lists([(e1_its, alpha), (e2_its, 1.0 - alpha)], k=3.0, max_n=60, depth_per_list=40)

gl_fuse = _load_py_module("gl_fuse", SIM_ASSETS_DIR / "casmi26-glacier" / "gl_fuse.py")
ice_fuse = _load_py_module("ice_fuse", SIM_ASSETS_DIR / "casmi26-iceberg" / "fuse.py")

ordered_mids = sorted(target_mids, key=lambda m: (1 if lib_max_by_mid.get(m, 0.0) >= 0.90 else 0))
cands_by_mid: Dict[str, List[str]] = {}
for mid in ordered_mids:
    its = fused_by_mid.get(mid, [])
    if len(its) >= 2:
        cs = ice_fuse.ice_candidates([it["smiles"] for it in its], [it["formula"] for it in its], top_n=40)
        if cs:
            cands_by_mid[mid] = cs


def _run_sim_sharded(sim_name: str, items_in: list, workdir: Path, budget_s: float) -> Dict[str, Dict[str, Optional[float]]]:
    workdir.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu >= 1 else ["cpu"]
    if len(devs) == 1 or len(items_in) < 2:
        devs, shards = [devs[0]], [items_in]
    else:
        shards = [items_in[i :: len(devs)] for i in range(len(devs))]

    def _run_one(idx, dev, shard):
        sub = workdir / f"{sim_name}_gpu{idx}"
        if sim_name == "glacier":
            return gl_fuse.run_gl(str(SIM_ASSETS_DIR / "casmi26-glacier"), shard, workdir=str(sub), device=dev, budget_s=budget_s, site="none", wheels=str(SIM_ASSETS_DIR / "casmi26-iceberg" / "wheels"), extra_args=["--any-rdkit"])
        return ice_fuse.run_ice(str(SIM_ASSETS_DIR / "casmi26-iceberg"), shard, workdir=str(sub), device=dev, budget_s=budget_s, site="none", extra_args=["--any-rdkit"])

    merged: Dict[str, Dict[str, Optional[float]]] = {}
    if len(devs) > 1:
        with ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for r in ex.map(lambda a: _run_one(*a), [(i, d, s) for i, (d, s) in enumerate(zip(devs, shards)) if s]):
                merged.update(r)
    else:
        merged.update(_run_one(0, devs[0], shards[0]))
    return merged


sim_items = [it for it in ice_fuse.build_ice_input(test_df, cands_by_mid, covered_only=True) if it.get("spectra")] if cands_by_mid else []
sim_workdir = WORK_ROOT / "_sim_work"
gl_out: Dict[str, Dict[str, Optional[float]]] = {}
ice_out: Dict[str, Dict[str, Optional[float]]] = {}
rem_s = max(0.0, MAX_RUNTIME_S - (time.time() - T_NOTEBOOK_START) - 1800.0)
if sim_items and rem_s > 60.0:
    print(f"  [Stage 3a] Running dual-GPU GLACIER on {len(sim_items)} covered molecules", flush=True)
    gl_out = _run_sim_sharded("glacier", sim_items, sim_workdir, min(rem_s * 0.45, 7200.0))
if torch.cuda.is_available():
    torch.cuda.empty_cache()
rem_s = max(0.0, MAX_RUNTIME_S - (time.time() - T_NOTEBOOK_START) - 1800.0)
if sim_items and rem_s > 120.0:
    print(f"  [Stage 3b] Running dual-GPU ICEBERG on {len(sim_items)} covered molecules", flush=True)
    ice_out = _run_sim_sharded("iceberg", sim_items, sim_workdir, min(rem_s * 0.85, 14400.0))
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Uncovered-query MetFrag-lite fallback (negative-mode-only queries with zero GLACIER/ICEBERG coverage)
mf_uncov: Dict[str, Dict[str, float]] = {}
if npx_dir is not None and (npx_dir / "eng_pv.py").is_file():
    if "eng_pv" in sys.modules:
        pv_mf = sys.modules["eng_pv"]
    else:
        e2_code_dir = ASSET_VIEW / "e2_code"
        e2_code_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(npx_dir / "eng_pv.py", e2_code_dir / "eng_pv.py")
        if str(e2_code_dir) not in sys.path:
            sys.path.insert(0, str(e2_code_dir))
        import eng_pv as pv_mf
    uncov_qis = [
        qi for qi, q in enumerate(queries)
        if lib_max_by_mid.get(q["mid"], 0.0) < 0.90
        and len(fused_by_mid.get(q["mid"], [])) >= 2
        and not gl_out.get(q["mid"]) and not ice_out.get(q["mid"])
    ]
    if uncov_qis:
        uc_smis = {it["smiles"] for qi in uncov_qis for it in fused_by_mid[queries[qi]["mid"]][:25]}
        fmap_mf = {s: pv_mf.frag_masses_safe(s) for s in uc_smis}
        for qi in uncov_qis:
            q = queries[qi]; mid = q["mid"]
            sps = [pv_mf._clean(s["mz"], s["it"], pv_mf.CFG.INT_FLOOR, pv_mf.CFG.MAX_PEAKS, 1.0, False) for s in q["spectra"]]
            sps = [(np.asarray(x, float), np.asarray(y, float)) for x, y in sps if len(x)]
            m_avg = float(np.mean([int(s["mode"]) for s in q["spectra"]])) if q["spectra"] else 1.0
            mf_uncov[mid] = {
                it["smiles"]: (max(pv_mf.explain_score(fmap_mf[it["smiles"]], x, y, mode=m_avg, tol=pv_mf.CFG.MZ_TOL) for x, y in sps) if sps else 0.0)
                for it in fused_by_mid[mid][:25] if it["smiles"] in fmap_mf
            }

# Rerank with continuous RRF scores preserved (`use_rank_base_score=False`) + `gl_ice_avg=0.50`
cur_lists_by_mid: Dict[str, List[dict]] = {}
for mid in target_mids:
    its = list(fused_by_mid.get(mid, []))
    lmax = lib_max_by_mid.get(mid, 0.0)
    if len(its) >= 2 and lmax < 0.90:
        smis = [it["smiles"] for it in its]; keys = [it["key"] for it in its]
        raw_s = [float(it["score"]) for it in its]; forms = [it.get("formula", "") for it in its]
        ord_idx = gl_fuse.rerank_multi(smis, keys, raw_s, forms, [gl_out.get(mid, {}), ice_out.get(mid, {})], [0.50, 0.50], top_n=40)
        its = [its[i] for i in ord_idx]
        if mid in mf_uncov:
            smis2 = [it["smiles"] for it in its]; keys2 = [it["key"] for it in its]
            raw_s2 = [float(it["score"]) for it in its]; forms2 = [it.get("formula", "") for it in its]
            ord2 = gl_fuse.rerank_multi(smis2, keys2, raw_s2, forms2, [mf_uncov[mid]], [0.15], top_n=25)
            its = [its[i] for i in ord2]
    cur_lists_by_mid[mid] = its

STAGE_TIMINGS["stage3_fusion_sims"] = round(time.time() - t_s3, 2)
print(f"[Stage 3] Fusion + Simulators + MetFrag fallback finished in {STAGE_TIMINGS['stage3_fusion_sims']:.1f}s", flush=True)
"""


CELL5_STAGE4_EXTLIB_NEURAL = r"""# Stage 4: Clean ExtLib Overlay (NIST-filtered GNPS + MassBank) + 4 Cross-Modal Neural Scorers (GPU LUT)
extlib_hit_mids: Set[str] = set()

if HAS_EXTLIB:
    t_ex = time.time()

    def _prep_spec(mz_a, it_a, prec: float):
        mz_a, it_a = np.asarray(mz_a, np.float32), np.asarray(it_a, np.float32)
        kp = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0) & (it_a > 0) & (mz_a < prec - 1.5)
        if not kp.any():
            kp = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0) & (it_a > 0)
        mz_a, it_a = mz_a[kp], it_a[kp]
        if len(mz_a) == 0:
            return mz_a, it_a
        if len(mz_a) > 128:
            top = np.argsort(-it_a, kind="stable")[:128]; mz_a, it_a = mz_a[top], it_a[top]
        ord_m = np.argsort(mz_a, kind="mergesort"); mz_a, it_a = mz_a[ord_m], it_a[ord_m]
        mx = float(it_a.max()); amp = np.sqrt(it_a / mx) if mx > 0 else it_a
        nrm = float(np.linalg.norm(amp))
        return mz_a, (amp / nrm if nrm > 1e-12 else amp).astype(np.float32)

    def _greedy_cos(qm, qa, rm, ra, tol=0.01):
        opts = []
        for i, m in enumerate(qm):
            lo, hi = int(np.searchsorted(rm, m - tol - 1e-5)), int(np.searchsorted(rm, m + tol + 1e-5, side="right"))
            for j in range(lo, hi):
                w = float(qa[i] * ra[j])
                if w > 0:
                    opts.append((w, i, j))
        if not opts:
            return 0.0, 0
        opts.sort(reverse=True); uq, ur, tot, nm = set(), set(), 0.0, 0
        for w, i, j in opts:
            if i not in uq and j not in ur:
                uq.add(i); ur.add(j); tot += w; nm += 1
        return float(tot), int(nm)

    rec_p, rec_pol, rec_ad, rec_sm, rec_sp = [], [], [], [], []
    if ext_gnps_dir is not None and (ext_gnps_dir / "ext_meta.parquet").is_file():
        df_g = pd.read_parquet(ext_gnps_dir / "ext_meta.parquet")
        ok_g = ~(df_g["source_library"].fillna("").str.lower().str.contains("nist", regex=False) | df_g["licence"].fillna("").str.lower().str.contains("nist", regex=False))
        ok_g &= df_g["normalized_smiles"].notna() & df_g["precursor_mz"].notna()
        kidx = np.flatnonzero(ok_g.to_numpy())
        gmz, gin = np.load(ext_gnps_dir / "ext_mz.npy", mmap_mode="r"), np.load(ext_gnps_dir / "ext_in.npy", mmap_mode="r")
        pr_l = df_g.iloc[kidx]["precursor_mz"].to_numpy(np.float64)
        io_l = df_g.iloc[kidx]["ionization_mode"].fillna("").astype(str).tolist()
        ad_l = df_g.iloc[kidx]["adduct"].fillna("").astype(str).tolist()
        sm_l = df_g.iloc[kidx]["normalized_smiles"].fillna("").astype(str).tolist()
        for li, oi in enumerate(kidx):
            mzs, ins = np.asarray(gmz[oi], np.float32), np.asarray(gin[oi], np.float32)
            nz = (mzs > 0) & (ins > 0)
            if int(nz.sum()) < 4: continue
            mzs, ins = mzs[nz], ins[nz]; prec = float(pr_l[li])
            cut = mzs < prec - 1.5
            if int(cut.sum()) >= 3: mzs, ins = mzs[cut], ins[cut]
            nrm = float(np.linalg.norm(ins))
            if nrm <= 1e-12: continue
            ads = ad_l[li]; ion = io_l[li].lower()
            pol = 1 if ion.startswith("pos") else (-1 if ion.startswith("neg") else (1 if ads.endswith("+") else -1))
            rec_p.append(prec); rec_pol.append(pol); rec_ad.append(ads); rec_sm.append(sm_l[li]); rec_sp.append((mzs.copy(), (ins / nrm).copy()))

    if ext_mb_dir is not None and (ext_mb_dir / "spectra.parquet").is_file():
        mb = pd.read_parquet(ext_mb_dir / "spectra.parquet", columns=["source", "smiles", "precursor_mz", "adduct", "ion_mode", "mzs", "intensities"])
        mb = mb[(~mb["source"].fillna("").str.lower().str.contains("nist", regex=False)) & mb["smiles"].notna() & mb["precursor_mz"].notna()]
        ad_map = {"[M+HCOO]-": "[M+CH2O2-H]-", "[M+CH3COO]-": "[M+C2H4O2-H]-", "[M+CH3COOH-H]-": "[M+C2H4O2-H]-"}
        for r in mb.itertuples(index=False):
            prec = float(r.precursor_mz); mzs, amp = _prep_spec(r.mzs, r.intensities, prec)
            if len(mzs) < 4: continue
            ad = ad_map.get(str(r.adduct), str(r.adduct)); ion = str(r.ion_mode).lower()
            pol = 1 if ion.startswith("pos") else (-1 if ion.startswith("neg") else (1 if ad.endswith("+") else -1))
            rec_p.append(prec); rec_pol.append(pol); rec_ad.append(ad); rec_sm.append(str(r.smiles)); rec_sp.append((mzs, amp))

    p_arr, pol_arr = np.asarray(rec_p, np.float64), np.asarray(rec_pol, np.int8)
    ext_idx = {}
    for pol in (1, -1):
        ix = np.flatnonzero(pol_arr == pol); o = ix[np.argsort(p_arr[ix], kind="mergesort")]
        ext_idx[pol] = dict(prec=p_arr[o], ad=[rec_ad[i] for i in o], sm=[rec_sm[i] for i in o], sp=[rec_sp[i] for i in o])
    del rec_p, rec_pol, rec_ad, rec_sm, rec_sp

    n_ext_hits = 0
    for q in queries:
        mid = q["mid"]
        if lib_max_by_mid.get(mid, 0.0) >= 0.95:
            continue
        best_c, best_hit = -1.0, None
        for sp in q["spectra"]:
            pol, prec, ad = int(sp["mode"]), float(sp["prec"]), str(sp.get("adduct", ""))
            qm, qa = _prep_spec(sp["mz"], sp["it"], prec)
            if len(qm) < 4 or pol not in ext_idx: continue
            d_pol = ext_idx[pol]; da = max(0.005, prec * 1e-5)
            for j in range(int(np.searchsorted(d_pol["prec"], prec - da)), int(np.searchsorted(d_pol["prec"], prec + da, side="right"))):
                if ad and d_pol["ad"][j] and d_pol["ad"][j] != ad:
                    continue
                cos, npk = _greedy_cos(qm, qa, d_pol["sp"][j][0], d_pol["sp"][j][1])
                if npk >= 4 and cos > best_c:
                    sk = _score_key_cached(d_pol["sm"][j])
                    if sk:
                        best_c, best_hit = cos, (sk, d_pol["sm"][j], cos)
        if best_hit is not None and best_hit[2] >= 0.75:
            sk, smi, cos = best_hit
            its = cur_lists_by_mid.get(mid, [])
            ex = next((it for it in its if it["key"] == sk), None)
            hit_it = dict(ex) if ex is not None else dict(smiles=smi, key=sk, formula="", score=cos, source="extlib")
            rest = [it for it in its if it["key"] != sk]
            if cos >= 0.85:
                hit_it["score"] = max(float(hit_it["score"]), (float(its[0]["score"]) + 0.1) if its else 1.0)
                cur_lists_by_mid[mid] = [hit_it] + rest
                extlib_hit_mids.add(mid); n_ext_hits += 1
            elif not (its and its[0]["key"] == sk) and rest:
                cur_lists_by_mid[mid] = [rest[0], hit_it] + rest[1:]
                n_ext_hits += 1

    del ext_idx; gc.collect()
    STAGE_TIMINGS["stage4a_extlib"] = round(time.time() - t_ex, 2)
    print(f"  [Stage 4a] ExtLib overlay applied ({n_ext_hits} hits) in {STAGE_TIMINGS['stage4a_extlib']:.1f}s", flush=True)

# Stage 4b: 4-Model Cross-Modal Neural Scorers (GPU LUT bit-unpack)
_nn_specs = [
    ("v8", 0.375, scorer_v8_dir, None),
    ("own", 0.175, scorer_own_dir, None),
    ("x1full", 0.175, scorer_x1_dir, (scorer_own_dir / "model.py") if scorer_own_dir else None),
    ("timstof", 0.275, scorer_tims_dir, None),
]
_avail_nn = [(n, w, d, mpy) for n, w, d, mpy in _nn_specs if d is not None and (d / "final_model.pt").is_file() and (mpy or (d / "model.py")).is_file()]
if _avail_nn:
    t_nn = time.time()
    from rdkit import Chem as _RC2, RDLogger as _RL2
    from rdkit.Chem import rdFingerprintGenerator as _RFG2
    from rdkit.Chem.MolStandardize import rdMolStandardize as _RMS2
    _RL2.DisableLog("rdApp.*")
    mgen_nn = _RFG2.GetMorganGenerator(radius=2, fpSize=2048)
    taut_p = _RMS2.CleanupParameters(); taut_p.maxTautomers = 64; taut_p.maxTransforms = 128
    taut_nn = _RMS2.TautomerEnumerator(taut_p)

    all_top40 = sorted({it["smiles"] for mid in target_mids for it in cur_lists_by_mid.get(mid, [])[:40] if it.get("smiles")})
    valid_s, fp_no_l, fp_t_l = [], [], []
    for s in all_top40:
        mol = _RC2.MolFromSmiles(s)
        if mol is None: continue
        try:
            _RC2.RemoveStereochemistry(mol)
            f0 = np.packbits(mgen_nn.GetFingerprintAsNumPy(mol).astype(np.uint8))
            f1 = np.packbits(mgen_nn.GetFingerprintAsNumPy(taut_nn.Canonicalize(mol)).astype(np.uint8))
            valid_s.append(s); fp_no_l.append(f0); fp_t_l.append(f1)
        except Exception:
            pass
    smi2ix = {s: i for i, s in enumerate(valid_s)}
    pk_no = np.stack(fp_no_l, axis=0) if fp_no_l else np.zeros((0, 256), np.uint8)
    pk_t = np.stack(fp_t_l, axis=0) if fp_t_l else np.zeros((0, 256), np.uint8)

    _AD10 = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+Cl]-", "[M+FA-H]-", "[M+H-H2O]+", "[M+2H]2+", "[M-2H]2-"]
    _ADAL = {"[M+CH2O2-H]-": "[M+FA-H]-", "[M+HCOO]-": "[M+FA-H]-"}
    dev_nn = "cuda:0" if torch.cuda.is_available() else "cpu"
    bits_lut = torch.tensor([[(bv >> b) & 1 for b in range(7, -1, -1)] for bv in range(256)], dtype=torch.float32, device=dev_nn)

    nn_raw: Dict[str, np.ndarray] = {}
    q_mids_idx = {mid: qi for qi, mid in enumerate(target_mids)}
    # Prepare query spectrum tensors once
    q_p, q_l, q_m, q_a, q_spans = [], [], [], [], []
    for q in queries:
        s0 = len(q_p)
        for sp in (q["spectra"] or [dict(mz=[100.0], it=[1.0], prec=200.0, mode=1, adduct="[M+H]+", ce=np.nan)]):
            mz_a, it_a = np.asarray(sp["mz"], np.float32).reshape(-1), np.asarray(sp["it"], np.float32).reshape(-1)
            kp = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0) & (it_a > 0)
            mz_a, it_a = mz_a[kp], it_a[kp]
            if not len(mz_a): mz_a, it_a = np.array([100.0], np.float32), np.array([1.0], np.float32)
            ix = np.argsort(-it_a, kind="stable")[:96]; ix = ix[np.argsort(mz_a[ix], kind="stable")]
            mz_a, it_a = mz_a[ix], it_a[ix]; it_a /= max(float(it_a.max()), 1e-9)
            p_arr = np.zeros((96, 4), np.float32)
            p_arr[:len(mz_a)] = np.stack([mz_a/1000.0, np.sqrt(it_a), np.log1p(100.0*it_a)/np.log(101.0), (float(sp["prec"])-mz_a)/1000.0], 1)
            ce = float(sp.get("ce", np.nan))
            mt_arr = np.array([float(sp["prec"])/1000.0, np.clip(ce, 0, 500)/100.0 if np.isfinite(ce) else 0.0, 1.0 if np.isfinite(ce) else 0.0, float(sp["mode"])], np.float32)
            ad_s = _ADAL.get(str(sp.get("adduct", "")), str(sp.get("adduct", "")))
            q_p.append(p_arr); q_l.append(len(mz_a)); q_m.append(mt_arr); q_a.append(_AD10.index(ad_s) + 1 if ad_s in _AD10 else 0)
        q_spans.append((s0, len(q_p)))

    t_qp = torch.as_tensor(np.stack(q_p), device=dev_nn, dtype=torch.float32)
    t_ql = torch.as_tensor(np.asarray(q_l, np.int64), device=dev_nn, dtype=torch.long)
    t_qm = torch.as_tensor(np.stack(q_m), device=dev_nn, dtype=torch.float32)
    t_qa = torch.as_tensor(np.asarray(q_a, np.int64), device=dev_nn, dtype=torch.long)

    w_tot = sum(w for _, w, _, _ in _avail_nn)
    comb_mat = np.zeros((len(queries), len(valid_s)), dtype=np.float64)
    for m_name, w, bdir, mpy in _avail_nn:
        cfg_n = json.loads((bdir / ("config.json" if (bdir / "config.json").is_file() else "config_used.json")).read_text())
        mmod = _load_py_module(f"nb_nn_{m_name}", mpy or (bdir / "model.py"))
        net = mmod.SpectrumCandidateModel(cfg_n).to(dev_nn)
        ck = torch.load(bdir / "final_model.pt", map_location=dev_nn, weights_only=True)
        net.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
        net.eval()
        with torch.inference_mode():
            zs_l, ps_l = [], []
            for i in range(0, len(t_qp), 256):
                z, p = net.encode_spectra(t_qp[i:i+256], t_ql[i:i+256], t_qm[i:i+256], t_qa[i:i+256])
                zs_l.append(z); ps_l.append(p)
            zc, pc = torch.cat(zs_l, 0), torch.cat(ps_l, 0)
            qz_t = torch.stack([zc[a:b].mean(0) for a, b in q_spans], 0)
            qp_t = torch.stack([pc[a:b].mean(0) for a, b in q_spans], 0)

            pk_src = pk_no if m_name == "v8" else pk_t
            m_mat = np.zeros((len(queries), len(valid_s)), dtype=np.float32)
            for b0 in range(0, len(pk_src), 4096):
                b1 = min(b0 + 4096, len(pk_src))
                fp_b = bits_lut[torch.as_tensor(pk_src[b0:b1], device=dev_nn, dtype=torch.long)].reshape(b1 - b0, 2048)
                zm_b = net.encode_molecules(fp_b)
                sc_b = zm_b @ qz_t.T
                if m_name != "timstof":
                    sc_b = sc_b / float(cfg_n.get("temperature", 0.1)) + float(cfg_n.get("fp_score_weight", 2.0)) * (fp_b @ qp_t.T) / 2048.0
                m_mat[:, b0:b1] = sc_b.T.cpu().numpy()

        # Accumulate per-query z-scored top-40 scores weighted by (w / w_tot)
        for qi, mid in enumerate(target_mids):
            its = cur_lists_by_mid.get(mid, [])[:40]
            ixs = [smi2ix.get(it["smiles"], -1) for it in its]
            vals = np.array([m_mat[qi, ix] if ix >= 0 else np.nan for ix in ixs], dtype=np.float64)
            ok = np.isfinite(vals)
            if ok.sum() >= 2 and np.std(vals[ok]) > 1e-8:
                z = np.zeros_like(vals)
                z[ok] = (vals[ok] - np.mean(vals[ok])) / np.std(vals[ok])
                valid_j = [j for j, ix in enumerate(ixs) if ix >= 0 and np.isfinite(vals[j])]
                comb_mat[qi, [ixs[j] for j in valid_j]] += (w / w_tot) * z[valid_j]
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    lam_nn = 0.40 if HAS_EXTLIB else 0.60
    for qi, mid in enumerate(target_mids):
        if lib_max_by_mid.get(mid, 0.0) >= 0.90:
            continue
        its = cur_lists_by_mid.get(mid, [])
        top = its[:40]
        if len(top) < 2:
            continue
        sc_arr = np.array([comb_mat[qi, smi2ix[it["smiles"]]] if it["smiles"] in smi2ix else 0.0 for it in top], dtype=np.float64)
        if np.std(sc_arr) > 1e-8:
            rk_log = -np.log(np.arange(1, len(top) + 1, dtype=np.float64))
            z_rk = (rk_log - rk_log.mean()) / (rk_log.std() + 1e-9)
            z_sc = (sc_arr - sc_arr.mean()) / (sc_arr.std() + 1e-9)
            ord_nn = np.argsort(-(z_rk + lam_nn * z_sc), kind="stable")
            cur_lists_by_mid[mid] = [top[int(i)] for i in ord_nn] + list(its[40:])

    STAGE_TIMINGS["stage4b_neural_scorers"] = round(time.time() - t_nn, 2)
    print(f"  [Stage 4b] {len(_avail_nn)} Cross-Modal Neural Scorers finished in {STAGE_TIMINGS['stage4b_neural_scorers']:.1f}s", flush=True)
"""


CELL6_STAGE5_DL1_FR325 = r"""# Stage 5: D-L1 Molecular Network (SpecCache Fast Loader) + FR 3-25 Fragment Re-Ranker
# 5a: D-L1 Anchored Molecular Neighbour Network (clean _NNET_NOTEBOOK=False import)
if HAS_DL1 and (time.time() - T_NOTEBOOK_START) < (MAX_RUNTIME_S - 900.0):
    t_dl = time.time()
    ns_dl1 = {"__name__": "x21_nnet_dl1_nb", "_NNET_NOTEBOOK": False}
    dl1_src = (x21_dir / "x21_nnet_dl1.py").read_text(encoding="utf-8").replace("_NNET_NOTEBOOK = True", "_NNET_NOTEBOOK = False")
    exec(compile(dl1_src, "x21_nnet_dl1_nb", "exec"), ns_dl1)

    # Build consensus library rapidly from UNIFIED_WORK spec_cache (seconds vs scanning train.parquet)
    off = np.load(UNIFIED_WORK / "spec_off.npy", mmap_mode="r")
    mz = np.load(UNIFIED_WORK / "spec_mz.npy", mmap_mode="r")
    it = np.load(UNIFIED_WORK / "spec_it.npy", mmap_mode="r")
    meta = pd.read_parquet(UNIFIED_WORK / "spec_meta.parquet", columns=["sid", "adduct", "precursor_mz"])
    st = pd.read_parquet(UNIFIED_WORK / "train_structs.parquet", columns=["sid", "inchikey14", "smiles", "key"])
    sid_to_ik = st["key"].astype(str).to_numpy()
    sid_to_smi = st["smiles"].astype(str).to_numpy()

    ad_arr = meta["adduct"].astype(str).to_numpy()
    sel = np.flatnonzero(np.isin(ad_arr, ["[M+H]+", "[M-H]-"]) & np.isfinite(meta["precursor_mz"].to_numpy(np.float64)))
    sids_s, ads_s, precs_s = meta["sid"].to_numpy(np.int64)[sel], ad_arr[sel], meta["precursor_mz"].to_numpy(np.float64)[sel]
    g_code = sids_s * 2 + (ads_s == "[M-H]-").astype(np.int64)
    og = np.argsort(g_code, kind="mergesort"); gcs = g_code[og]
    is_new = np.ones(len(gcs), bool); is_new[1:] = gcs[1:] != gcs[:-1]; starts_g = np.flatnonzero(is_new)
    keep_pos = np.concatenate([og[int(starts_g[i]) : min(int(starts_g[i]) + 8, int(starts_g[i+1]) if i+1 < len(starts_g) else len(gcs))] for i in range(len(starts_g))])
    orig_r, ksids, kads, kprecs, kg = sel[keep_pos], sids_s[keep_pos], ads_s[keep_pos], precs_s[keep_pos], g_code[keep_pos]
    ug_vals, inv_g = np.unique(kg, return_inverse=True); n_g = len(ug_vals)
    g_prec = pd.Series(kprecs).groupby(inv_g).median().to_numpy(np.float64)
    gc_ch = np.ones(len(inv_g), bool); gc_ch[1:] = inv_g[1:] != inv_g[:-1]
    f_ig = np.zeros(n_g, np.int64); f_ig[inv_g[gc_ch]] = np.flatnonzero(gc_ch)
    g_sid, g_ad = ksids[f_ig], kads[f_ig]
    g_ik = sid_to_ik[g_sid]
    ml, wl, gl = [], [], []
    for li, ri in enumerate(orig_r):
        a, b = int(off[ri]), int(off[ri+1])
        if b <= a: continue
        mm, ww = np.asarray(mz[a:b], float), np.asarray(it[a:b], float)
        ok_p = np.isfinite(mm) & np.isfinite(ww) & (ww >= 0)
        if not ok_p.any(): continue
        mm, ww = mm[ok_p], ww[ok_p]; mx = float(ww.max())
        if mx <= 0: continue
        ml.append(mm); wl.append(ww / mx); gl.append(np.full(len(mm), inv_g[li], np.int64))
    ug, ub, amp = ns_dl1["_nnet_lib_finish"](np.concatenate(ml), np.concatenate(wl), np.concatenate(gl), g_prec, n_g)
    counts_g = np.bincount(ug, minlength=n_g)
    dl1_lib = {}
    for ad in ("[M+H]+", "[M-H]-"):
        gm = (counts_g > 0) & (g_ad == ad); grps = np.flatnonzero(gm); tk = gm[ug]
        ug_s, ub_s, am_s = ug[tk], ub[tk], amp[tk]; o_s = np.lexsort((ub_s, ug_s))
        dl1_lib[ad] = dict(ptr=np.concatenate([[0], np.cumsum(counts_g[grps])]), bins=ub_s[o_s], amp=am_s[o_s], prec=g_prec[grps], ik=np.asarray([g_ik[x] for x in grps], object))
    dl1_structs = {sid_to_ik[int(s)]: sid_to_smi[int(s)] for s in np.unique(g_sid)}
    del off, mz, it, meta, st, ml, wl, gl

    # Query consensus spectra for D-L1
    dl1_qspec = {}
    for q in queries:
        mid = q["mid"]
        by_a: Dict[str, list] = {}
        for sp in q["spectra"]:
            if sp.get("adduct") in ("[M+H]+", "[M-H]-"): by_a.setdefault(sp["adduct"], []).append(sp)
        for ad, sps in by_a.items():
            prec = float(np.median([s["prec"] for s in sps]))
            ms = [np.asarray(s["mz"], float) for s in sps if len(s["mz"])]
            ws = [np.asarray(s["it"], float) / max(float(np.max(s["it"])), 1e-9) for s in sps if len(s["mz"]) and np.any(s["it"] > 0)]
            if not ms or not ws: continue
            m_c, w_c = np.concatenate(ms), np.concatenate(ws)
            kp = m_c < prec - 1.5; m_c, w_c = m_c[kp], w_c[kp]
            if not len(m_c): continue
            bins, inv = np.unique(np.round(m_c, 2), return_inverse=True)
            mxa = np.zeros(len(bins)); np.maximum.at(mxa, inv, w_c)
            top_b = np.argsort(-mxa)[:120]; bn = bins[top_b]; am = np.sqrt(mxa[top_b]); am /= max(float(np.linalg.norm(am)), 1e-12)
            oo = np.argsort(bn); dl1_qspec.setdefault(mid, {})[ad] = (bn[oo], am[oo], prec)

    graph = ns_dl1["build_graph"](dl1_qspec)
    deltas = ns_dl1["edge_deltas"](dl1_qspec, graph)
    lib_edges = ns_dl1["select_library_edges"](ns_dl1["library_raw_edges"](dl1_qspec, dl1_lib))
    top25_smis = {mid: [it["smiles"] for it in cur_lists_by_mid.get(mid, [])[:25]] for mid in target_mids if len(cur_lists_by_mid.get(mid, [])) >= 2}
    out_dl1 = ns_dl1["rerank_net"](top25_smis, graph, lam=0.35, steps=2, lib_edges=lib_edges, structures=dl1_structs, deltas=deltas, mass_on=True)
    base_dl1 = ns_dl1["rerank_net"](top25_smis, graph, lam=0.35, steps=1)
    out_dl1 = ns_dl1["lock_rank1"](base_dl1, out_dl1)
    for mid, n_smis in out_dl1.items():
        if lib_max_by_mid.get(mid, 0.0) >= 0.90 or mid in extlib_hit_mids:
            continue
        its = cur_lists_by_mid[mid]
        m_map = {it["smiles"]: it for it in its[:25]}
        cur_lists_by_mid[mid] = [dict(m_map[s]) for s in n_smis if s in m_map] + list(its[25:])

    del dl1_lib, dl1_structs, dl1_qspec; gc.collect()
    STAGE_TIMINGS["stage5a_dl1"] = round(time.time() - t_dl, 2)
    print(f"  [Stage 5a] D-L1 network rerank finished in {STAGE_TIMINGS['stage5a_dl1']:.1f}s", flush=True)

# 5b: FR 3-25 Learned Fragment Re-Ranker (direct module load, zero top-level traceback)
if HAS_FR325 and (time.time() - T_NOTEBOOK_START) < (MAX_RUNTIME_S - 600.0):
    t_fr = time.time()
    ff = _load_py_module("fr_fragfeat", fr325_dir / "fragfeat.py")
    md = _load_py_module("fr_model_mod", fr325_dir / "model.py")
    if ff.HAVE_NUMBA and ff.warmup():
        dev_fr = "cuda:0" if torch.cuda.is_available() else "cpu"
        ck_fr = torch.load(fr325_dir / "fr_model.pt", map_location="cpu", weights_only=True)
        a_fr = ck_fr.get("args", {})
        fr_net = md.FRNet(d=int(a_fr.get("d", 128)), layers=int(a_fr.get("layers", 5)), no_frag=bool(a_fr.get("no_frag", False)))
        fr_net.load_state_dict(ck_fr["state"]); fr_net.to(dev_fr).eval()

        def _score_fr_mol(sps, smi_list):
            spec_m = ff.merge_spectra(sps) if sps else None
            if spec_m is None or len(spec_m["mz"]) < 3:
                return None
            qt = ff.query_table(spec_m)
            feats = [ff.featurize(spec_m, qt, s) if s else None for s in smi_list]
            pos = [i for i, f in enumerate(feats) if f is not None]
            if not pos: return None
            fs = [feats[i] for i in pos]
            nn_ = np.array([f["node_cat"].shape[0] for f in fs], np.int32)
            ne_ = np.array([f["edge"].shape[0] for f in fs], np.int32)
            npk = np.array([f["peak_x"].shape[0] for f in fs], np.int32)
            nshift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
            edge = np.concatenate([f["edge"] for f in fs], 0).astype(np.int64) + np.repeat(nshift, ne_)[:, None]
            px = np.zeros((len(fs), int(npk.max()), 7), np.float32); pm = np.zeros((len(fs), int(npk.max())), bool)
            rr = np.repeat(np.arange(len(fs)), npk)
            cc = np.arange(int(npk.sum())) - np.repeat(np.concatenate([[0], np.cumsum(npk[:-1])]), npk)
            px[rr, cc] = np.concatenate([f["peak_x"] for f in fs], 0); pm[rr, cc] = True
            t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a)).to(dev_fr, dt)
            b = dict(
                node_cat=t(np.concatenate([f["node_cat"] for f in fs]), torch.long),
                node_x=t(np.concatenate([f["node_x"] for f in fs])),
                edge=t(edge, torch.long), edge_cat=t(np.concatenate([f["edge_cat"] for f in fs]), torch.long),
                edge_x=t(np.concatenate([f["edge_x"] for f in fs])), peak_x=t(px), peak_mask=t(pm, torch.bool),
                glob_x=t(np.stack([f["glob_x"] for f in fs])), graph=t(np.repeat(np.arange(len(fs)), nn_), torch.long), n_graphs=len(fs),
            )
            with torch.inference_mode():
                logits = fr_net(b).float().cpu().numpy()
            out_sc = [float("nan")] * len(smi_list)
            for i, v in zip(pos, logits): out_sc[i] = float(v)
            return out_sc

        for q in queries:
            mid = q["mid"]
            its = cur_lists_by_mid.get(mid, [])
            if len(its) < 3 or lib_max_by_mid.get(mid, 0.0) >= 0.90:
                continue
            top25 = its[:25]
            sps = [dict(mz=np.asarray(s["mz"], np.float64), it=np.asarray(s["it"], np.float64), adduct=str(s.get("adduct", "[M+H]+")), mode=int(s["mode"]), prec=float(s["prec"])) for s in q["spectra"]]
            try:
                sc_fr = _score_fr_mol(sps, [it["smiles"] for it in top25])
            except Exception:
                sc_fr = None
            if sc_fr is not None:
                sc_arr = np.asarray(sc_fr, np.float64); ok = np.isfinite(sc_arr)
                if ok.any():
                    z = np.zeros_like(sc_arr); v = sc_arr[ok]; sd = float(np.std(v))
                    z[ok] = 0.0 if sd < 1e-8 else (v - float(np.mean(v))) / sd
                    keep_n = 2 if mid in extlib_hit_mids else 1
                    if len(top25) > keep_n + 1:
                        tail = sorted([(-float(j + 1) + 2.0 * float(z[j]), j) for j in range(keep_n, len(top25))], key=lambda x: x[0], reverse=True)
                        cur_lists_by_mid[mid] = top25[:keep_n] + [top25[j] for _, j in tail] + list(its[25:])

        del fr_net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    STAGE_TIMINGS["stage5b_fr325"] = round(time.time() - t_fr, 2)
    print(f"  [Stage 5b] FR 3-25 fragment re-ranker finished in {STAGE_TIMINGS['stage5b_fr325']:.1f}s", flush=True)
"""


CELL7_STAGE6_HYGIENE = r"""# Stage 6: Formula Guard + E180X 1.1 + UNIQ 1.1 + Canonical RDKit SMILES & Strict IK14 Dedup + Verify
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
t_s6 = time.time()

# 6a. FPNet Element-Count Formula Guard (P, S, F, Cl, Br, I)
_FORM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_RARE_IDX = [(4, "P"), (5, "S"), (6, "F"), (7, "Cl"), (8, "Br"), (9, "I")]
for mid in target_mids:
    if lib_max_by_mid.get(mid, 0.0) >= 0.90:
        continue
    its = cur_lists_by_mid.get(mid, [])
    el_pred = el_pred_by_mid.get(mid)
    if len(its) < 2 or el_pred is None:
        continue
    top25 = its[:25]
    pen = np.zeros(len(top25), dtype=np.float64)
    for i, it in enumerate(top25):
        fm_str = it.get("formula", "")
        if not fm_str:
            p = chem.mol_props(it["smiles"])
            fm_str = p[0] if p is not None else ""
        if not fm_str:
            continue
        fc = {}
        for sym, num in _FORM_RE.findall(str(fm_str)):
            fc[sym] = fc.get(sym, 0) + (int(num) if num else 1)
        for idx, sym in _RARE_IDX:
            pv_e = float(el_pred[idx]); act = fc.get(sym, 0)
            if pv_e < 0.08 and act >= 1:
                pen[i] -= 1.0
            elif pv_e > 1.25 and act == 0:
                pen[i] -= 1.0
    if np.any(pen != 0):
        rk_l = -np.log(np.arange(1, len(top25) + 1, dtype=np.float64))
        z_rk = (rk_l - rk_l.mean()) / (rk_l.std() + 1e-9)
        ord_fg = np.argsort(-(z_rk + 0.5 * pen), kind="stable")
        cur_lists_by_mid[mid] = [top25[int(j)] for j in ord_fg] + list(its[25:])

# 6b. E180X 1.1: Demote synthetic-only train candidates absent from natural-product / bio / PCLite DBs
synth_only_keys: Set[str] = set()
if (UNIFIED_WORK / "train_structs.parquet").is_file():
    st_e180 = pd.read_parquet(UNIFIED_WORK / "train_structs.parquet", columns=["key", "inchikey14", "libmask"])
    exempt_k: Set[str] = set()
    if coco_dir is not None and (coco_dir / "coco_meta.pkl").is_file():
        exempt_k.update(str(k) for k in pickle.load(open(coco_dir / "coco_meta.pkl", "rb"))["keys"])
    if E2_BIO_DIR is not None and (E2_BIO_DIR / "bio_meta.pkl").is_file():
        exempt_k.update(str(k) for k in pickle.load(open(E2_BIO_DIR / "bio_meta.pkl", "rb"))["keys"])
    if E2_PCL_DIR is not None and (E2_PCL_DIR / "pubchemlite_meta.pkl").is_file():
        exempt_k.update(str(k) for k in pickle.load(open(E2_PCL_DIR / "pubchemlite_meta.pkl", "rb"))["keys"])
    if np_know_dir is not None and (np_know_dir / "natural_products.parquet").is_file():
        npk_d = pd.read_parquet(np_know_dir / "natural_products.parquet", columns=["ik14", "scorer_key"])
        exempt_k.update(npk_d["ik14"].astype(str)); exempt_k.update(npk_d["scorer_key"].astype(str))
    synth_bits = (1 << 0) | (1 << 1) | (1 << 8)
    for r in st_e180.itertuples(index=False):
        lm = int(r.libmask)
        if lm > 0 and (lm & ~synth_bits) == 0 and str(r.key) not in exempt_k and str(r.inchikey14) not in exempt_k:
            synth_only_keys.add(str(r.key))
    if synth_only_keys:
        for mid in target_mids:
            if lib_max_by_mid.get(mid, 0.0) >= 0.90:
                continue
            top25 = cur_lists_by_mid.get(mid, [])[:25]
            kept = [it for it in top25 if it["key"] not in synth_only_keys]
            dem = [it for it in top25 if it["key"] in synth_only_keys]
            if kept and dem:
                cur_lists_by_mid[mid] = kept + dem + list(cur_lists_by_mid[mid][25:])

# 6c. UNIQ 1.1: Resolve duplicate Rank-1 structures across test molecules
def _r1_margin(mid: str) -> float:
    lmax = lib_max_by_mid.get(mid, 0.0)
    if lmax >= 0.95 or mid in extlib_hit_mids:
        return 100.0 + lmax
    its = cur_lists_by_mid.get(mid, [])
    if len(its) >= 2:
        return max(1e-6, float(its[0].get("score", 1.0)) - float(its[1].get("score", 0.0))) + 0.1 * lmax
    return 0.0

for _ in range(3):
    owners: Dict[str, List[str]] = {}
    for mid in target_mids:
        its = cur_lists_by_mid.get(mid, [])
        if its: owners.setdefault(its[0]["key"], []).append(mid)
    changed = False
    for ky, mids in owners.items():
        if len(mids) <= 1: continue
        for loser in sorted(mids, key=_r1_margin, reverse=True)[1:]:
            if lib_max_by_mid.get(loser, 0.0) >= 0.95 or loser in extlib_hit_mids or len(cur_lists_by_mid[loser]) < 2:
                continue
            cur_lists_by_mid[loser] = [cur_lists_by_mid[loser][1], cur_lists_by_mid[loser][0]] + cur_lists_by_mid[loser][2:]
            changed = True
    if not changed:
        break

# 6d. Canonical RDKit SMILES & Strict Dual-IK14 Deduplication (raw ik14 + tautomer-canonical score_key)
_taut_e = rdMolStandardize.TautomerEnumerator()


def _canon_and_keys(smi: str) -> Optional[Tuple[str, str, str]]:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    can = Chem.MolToSmiles(mol, canonical=True)
    ik_raw = Chem.MolToInchiKey(mol)
    if not ik_raw or len(ik_raw) < 14:
        return None
    sk = _score_key_cached(can) or ik_raw[:14]
    return can, ik_raw[:14], sk


FALLBACK_CANON: List[Tuple[str, str, str]] = []
seen_fb: Set[str] = set()
for s in FALLBACK_POOL_SMILES:
    res = _canon_and_keys(s)
    if res is not None and res[1] not in seen_fb and res[2] not in seen_fb:
        seen_fb.add(res[1]); seen_fb.add(res[2]); FALLBACK_CANON.append(res)
    if len(FALLBACK_CANON) >= 25:
        break

pred_col = [c for c in sample_df.columns if c != "molecule_id"][0]
sub_rows = []
for mid in target_mids:
    seen_raw: Set[str] = set()
    seen_sk: Set[str] = set()
    kept_smis: List[str] = []
    for it in cur_lists_by_mid.get(mid, []):
        res = _canon_and_keys(it["smiles"])
        if res is None: continue
        can_s, ik_r, sk = res
        if ik_r in seen_raw or sk in seen_sk: continue
        seen_raw.add(ik_r); seen_sk.add(sk); kept_smis.append(can_s)
        if len(kept_smis) >= 25: break
    for fb_s, fb_r, fb_sk in FALLBACK_CANON:
        if len(kept_smis) >= 25: break
        if fb_r not in seen_raw and fb_sk not in seen_sk:
            seen_raw.add(fb_r); seen_sk.add(fb_sk); kept_smis.append(fb_s)
    sub_rows.append({"molecule_id": mid, pred_col: ";".join(kept_smis[:25])})

sub_df = pd.DataFrame(sub_rows)
sub_df.to_csv(OUT_SUBMISSION, index=False)

# Embedded strict verification matching src/verify_submission.py
assert list(sub_df.columns) == list(sample_df.columns), f"Bad columns: {list(sub_df.columns)}"
assert len(sub_df) == len(sample_df), f"Row count mismatch: {len(sub_df)} != {len(sample_df)}"
assert (sub_df["molecule_id"].astype(str).values == sample_df["molecule_id"].astype(str).values).all(), "molecule_id mismatch"
assert sub_df[pred_col].isna().sum() == 0, "NaNs found!"

n_cands = []
for idx, row in sub_df.iterrows():
    parts = [p.strip() for p in str(row[pred_col]).split(";") if p.strip()]
    assert 1 <= len(parts) <= 25, f"Row {idx} invalid count {len(parts)}"
    iks = set()
    for s in parts:
        mol = Chem.MolFromSmiles(s)
        assert mol is not None, f"Row {idx} invalid SMILES: {s}"
        ik14 = Chem.MolToInchiKey(mol)[:14]
        assert ik14 not in iks, f"Row {idx} duplicate ik14 {ik14}"
        iks.add(ik14)
    n_cands.append(len(parts))

STAGE_TIMINGS["stage6_hygiene_write"] = round(time.time() - t_s6, 2)
STAGE_TIMINGS["total_s"] = round(time.time() - T_NOTEBOOK_START, 2)
(WORK_ROOT / "runtime_stats.json").write_text(json.dumps(STAGE_TIMINGS, indent=2) + "\n")
print(f"[PASS] Wrote & verified {OUT_SUBMISSION} ({len(sub_df)} rows, mean_cands={np.mean(n_cands):.1f}, min={min(n_cands)}, max={max(n_cands)}) in {STAGE_TIMINGS['total_s']:.1f}s")
print("Stage timings:", json.dumps(STAGE_TIMINGS))
"""


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13.16"},
        },
        "cells": [
            {**c, "id": f"casmi-cell-{i}"}
            for i, c in enumerate(
                [
                    _md_cell(CELL0_MD),
                    _code_cell(CELL1_PREFLIGHT),
                    _code_cell(CELL2_STAGE1),
                    _code_cell(CELL3_STAGE2_E2),
                    _code_cell(CELL4_STAGE3_FUSION),
                    _code_cell(CELL5_STAGE4_EXTLIB_NEURAL),
                    _code_cell(CELL6_STAGE5_DL1_FR325),
                    _code_cell(CELL7_STAGE6_HYGIENE),
                ]
            )
        ],
    }
    out_path = REPO_ROOT / "submission.ipynb"
    out_path.write_text(json.dumps(nb, indent=2) + "\n")
    print(f"Wrote {out_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
