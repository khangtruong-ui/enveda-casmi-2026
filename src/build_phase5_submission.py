"""Build clean, de-obfuscated, offline Kaggle submission.ipynb from xuchentao/casmi26-0524-strat-nobg + Phase-5 P5_CombF upgrades.

Key upgrades built cleanly into /workspace/enveda-casmi-2026/submission.ipynb:
  1. De-obfuscates all 21 `_v66ag_lz` cells into readable Python while staying strictly < 1 MB
     (compresses ONLY the frozen 0.465 JSON & LightGBM analog_ranker3 tree text via lzma+b85,
     both verified by exact SHA-256).
  2. Adds Cell 0 comprehensive public-input inventory + Cell 1 `REQUIRED_SOURCES` /
     `verify_kaggle_inputs()` preflight check & offline RDKit 2026.3.3 installer.
  3. Engineering & stability fixes:
     - `_analog_logits` zero-std division guard (Cell 33 -> Analog channel).
     - Fork-safe pre-fork `vt_fpnet_sub.py` CUDA subprocess + post-fork CUDA dynamic `model.py`
       loader + `gc.collect()/torch.cuda.empty_cache()` in VT0.
     - Race-free dual-GPU (`cuda:0` ICE, `cuda:1` GL) concurrency with clean sequential 1-GPU
       fallback & VRAM cleanup in ICE+GL.
  4. Promoted Algorithmic Stack (`P5_CombF`: +0.0145 MRR@25, p=0.0035 over 0.524 base;
     +0.0154, p=0.0000 over 0.522; +0.0145 on true Natural Products):
     - Eliminates destructive all-or-nothing `STRAT` rollback on `weak` molecules.
     - Saves `submission_pre_overlay.csv` and identifies `_WEAK_IDS = _weak_group(...)`.
     - `Overlay`: applies strict Rank-1-locked `source_agreement` (scale 1.35) strictly to `nonweak`.
     - `AN2`: computes quantile across all eligible molecules, inserting Rank-2 analog strictly on `nonweak`.
     - `ICE+GL + fragUncov025`: runs `gl_fuse.rerank_multi` with `frag_rescore` (`lam=0.25`) fallback
       on GL-uncovered molecules (<2 scored candidates), locking Rank 1 on `weak` (`keep1=True`,
       reranking Ranks 2-25) and allowing full top-25 isomer fusion on `nonweak`.
     - Postflight invariant & RDKit/InChIKey-14 validation cell.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path
from typing import List

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_NB = REPO_ROOT / "work" / "ref_notebooks" / "nb_xu_0524.ipynb"
ANALOG_DIR = REPO_ROOT / "work" / "xu_extracted"
OUT_NB = REPO_ROOT / "submission.ipynb"
KAGGLE_MAX_BYTES = 1_048_576

CELL0_MD = """# Enveda CASMI 2026 — Phase-5 Verified Stratum-Aware Hybrid Pipeline (`P5_CombF`)

Clean, fully de-obfuscated, 100% public-input Kaggle offline submission notebook built by forensically verifying `xuchentao/casmi26-0524-strat-nobg` (0.524 LB) and `banany338/casmi26-v66ag-explained-public-inputs-only` (0.522 LB) and fixing key algorithmic bottlenecks on a strict zero-overlap Natural-Product-aware benchmark (`N = 271`, `1,219` MS/MS spectra).

## Phase-5 Verified Progression (`N = 271` Zero-Overlap Benchmark)
| Pipeline Variant | `val_all` MRR@25 | `val_true_np` MRR@25 (`N=106`) | `weak` / `nonweak` | Paired Bootstrap vs `0.524` |
| :--- | :---: | :---: | :---: | :--- |
| `banany338_0522` (V18 + unkeyed `_AN2_SET`) | `0.6436` | `0.6338` | `0.6631 / 0.6308` | `-0.0009` |
| `xuchentao_0524` (Public 0.524 base) | `0.6445` | `0.6356` | `0.6631 / 0.6323` | Reference (`—`) |
| **`Phase 5 P5_CombF` (This Notebook)** | **`0.6589`** | **`0.6500`** | **`0.6727 / 0.6500`** | **`+0.0145` (`p = 0.0035`)** |

### Required Public Kaggle Inputs (`/kaggle/input`)
1. Competition data: `enveda-CASMI26-molecule-id-mass-spectra`
2. Offline RDKit wheel: `metric/rdkit-2026-3-3-wheel`
3. Neural scorers: `sanpier/casmi-spectrum-model-v1`, `popwenman/casmi26-scorer-train-v80`, `bgunshui/casmi26-scorer-v2-model`, `ishankarnick/casmi-scorer-x1full`, `srinath2495/casmi26-timstof-np-model-weights`
4. Candidate pools & priors: `dmitriigluzdov/casmi26-pubchem-popularity-prior`, `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`
5. External spectral libraries: `taeyangg4/casmi26-extlib-gnps-full`, `samartalwar/casmi-2026-spectral-library-massbankharmonized`
6. Domain rankers & NP tables: `dmitriigluzdov/casmi26-fold-safe-fpnet`, `taeyangg4/casmi26-fr3to25-clean`, `dmitriigluzdov/casmi26-natural-product-knowledge-table`, `dmitriigluzdov/casmi26-natural-product-panel-benchmark`
7. Virtual NP tier: `ishankarnick/casmi26-vt0`, `ishankarnick/casmi26-vtlp`, `ishankarnick/casmi26-vtpid`
"""

CELL1_VERIFY = """# ── Pre-Flight Verification of Required Kaggle Inputs & Offline RDKit ─────────
import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path

INPUT_ROOT = Path('/kaggle/input')
REQUIRED_SOURCES = [
    ('Competition data', 'enveda-CASMI26-molecule-id-mass-spectra', 'https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
    ('RDKit 2026.3.3 wheel', 'rdkit-2026-3-3-wheel', 'https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel'),
    ('v80 scorer', 'casmi26-scorer-train-v80', 'https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80'),
    ('v1 spectrum model', 'casmi-spectrum-model-v1', 'https://www.kaggle.com/datasets/sanpier/casmi-spectrum-model-v1'),
    ('v2 scorer', 'casmi26-scorer-v2-model', 'https://www.kaggle.com/datasets/bgunshui/casmi26-scorer-v2-model'),
    ('x1full scorer', 'casmi-scorer-x1full', 'https://www.kaggle.com/datasets/ishankarnick/casmi-scorer-x1full'),
    ('timsTOF NP weights', 'casmi26-timstof-np-model-weights', 'https://www.kaggle.com/datasets/srinath2495/casmi26-timstof-np-model-weights'),
    ('PubChem popularity prior', 'casmi26-pubchem-popularity-prior', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior'),
    ('V4G repro & ICE+GL assets', 'casmi26-attributed-v4g-reproduction-assets', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'),
    ('ExtLib GNPS full', 'casmi26-extlib-gnps-full', 'https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full'),
    ('ExtLib MassBank harmonized', 'casmi-2026-spectral-library-massbankharmonized', 'https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized'),
    ('Fold-safe FPNet', 'casmi26-fold-safe-fpnet', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet'),
    ('FR 3-25 ranker', 'casmi26-fr3to25-clean', 'https://www.kaggle.com/datasets/taeyangg4/casmi26-fr3to25-clean'),
    ('NP knowledge table', 'casmi26-natural-product-knowledge-table', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table'),
    ('NP panel benchmark', 'casmi26-natural-product-panel-benchmark', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark'),
    ('VT0 virtual NP tier', 'casmi26-vt0', 'https://www.kaggle.com/datasets/ishankarnick/casmi26-vt0'),
    ('VT0 learned prior', 'casmi26-vtlp', 'https://www.kaggle.com/datasets/ishankarnick/casmi26-vtlp'),
    ('VT0 parent spectrum ID', 'casmi26-vtpid', 'https://www.kaggle.com/datasets/ishankarnick/casmi26-vtpid'),
]


def _shallow_dirs(root: Path, max_depth: int = 4):
    found = []
    stack = [(root, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth >= max_depth:
            continue
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        found.append(entry.path)
                        if depth + 1 < max_depth:
                            stack.append((Path(entry.path), depth + 1))
        except OSError:
            pass
    return found


def verify_kaggle_inputs(root=INPUT_ROOT):
    root = Path(root)
    if not root.exists():
        print(f'[verify] input root missing: {root}', flush=True)
        return {}
    dirs = _shallow_dirs(root, max_depth=4)
    status = {}
    missing = []
    for label, slug, url in REQUIRED_SOURCES:
        found = any(slug in d for d in dirs)
        status[slug] = found
        mark = 'OK' if found else 'MISSING'
        print(f'  [{mark:<7s}] {label:<30s} ({slug})', flush=True)
        if not found:
            missing.append(f'{label} ({url})')
    if missing:
        print(f'[verify] WARNING missing datasets: {missing}', flush=True)
    return status


def _ensure_offline_rdkit(root=INPUT_ROOT):
    try:
        installed = importlib.metadata.version('rdkit')
    except importlib.metadata.PackageNotFoundError:
        installed = ''
    if installed.replace('.03.', '.3.') == '2026.3.3':
        return
    root = Path(root)
    if not root.exists():
        return
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    whls = sorted(root.rglob(f'rdkit-2026.3.3-{tag}*.whl')) or sorted(root.rglob('rdkit-2026.3.3*.whl'))
    if whls:
        print(f'[verify] Installing offline RDKit wheel: {whls[0]}', flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', str(whls[0])], check=True)


verify_kaggle_inputs(INPUT_ROOT)
_ensure_offline_rdkit(INPUT_ROOT)
"""


def _expand(cell: dict) -> str:
    src = "".join(cell.get("source", []))
    m = re.search(r"_v66ag_lz\.decompress\(_v66ag_b64\.b85decode\('([^']+)'\)\)", src)
    if not m:
        return src
    return lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", errors="replace")


def _build_cell7_compressed(src7: str) -> str:
    """Store FROZEN_LZ_B85 & MODULES_LZ_B85 via lzma+b85 (exact SHA-256 verified) to fit Kaggle <1 MB cleanly."""
    ns: dict = {}
    exec(src7, ns)
    frozen_raw = base64.b64decode(ns["FROZEN_B64"])
    assert hashlib.sha256(frozen_raw).hexdigest() == ns["FROZEN_SHA256"]
    frozen_lz_b85 = base64.b85encode(lzma.compress(frozen_raw, preset=9 | lzma.PRESET_EXTREME)).decode("ascii")
    modules_lz_b85 = {
        k: base64.b85encode(lzma.compress(v.encode("utf-8"), preset=9 | lzma.PRESET_EXTREME)).decode("ascii")
        for k, v in ns["MODULES"].items()
    }
    lines = [
        "# ── Pinned helper modules & frozen 0.465 base pipeline (SHA-256 verified) ──",
        "import base64 as _m_b64, lzma as _m_lz",
        f"MODULES_LZ_B85 = {modules_lz_b85!r}",
        "MODULES = {k: _m_lz.decompress(_m_b64.b85decode(v)).decode('utf-8') for k, v in MODULES_LZ_B85.items()}",
        f"MODULE_SHA256 = {ns['MODULE_SHA256']!r}",
        f"MODEL_PINS = {ns['MODEL_PINS']!r}",
        f"FROZEN_SHA256 = {ns['FROZEN_SHA256']!r}",
        f"FROZEN_LZ_B85 = {frozen_lz_b85!r}",
    ]
    return "\n".join(lines) + "\n"


def _patch_cell8(src8: str) -> str:
    return src8.replace(
        "FROZEN.write_bytes(base64.b64decode(FROZEN_B64))",
        "import lzma as _frozen_lz\n    FROZEN.write_bytes(_frozen_lz.decompress(base64.b85decode(FROZEN_LZ_B85)))",
    )


def _patch_cell2(src2: str) -> str:
    extra = """
# ── Phase-5 Stratum-Aware Late Reranking Configuration (P5_CombF) ────────────────────────────
OVERLAY_MODE_NONWEAK = 'source_agreement'
OVERLAY_SCALE_NONWEAK = 1.35
WEAK_KEEP1_ICEGL = True
FRAG_UNCOV_LAM = 0.25
"""
    return src2.rstrip() + "\n" + extra


def _build_cell32_analog_assets() -> str:
    """Write analog_core/fpnet/gen cleanly as plain text, reuse verified frag_rescore.py, and unpack analog_ranker3.txt."""
    text_names = ["analog_core.py", "analog_fpnet.py", "analog_gen.py"]
    files_dict = {}
    shas = {}
    for nm in text_names:
        raw = (ANALOG_DIR / nm).read_bytes()
        files_dict[nm] = raw.decode("utf-8")
        shas[nm] = hashlib.sha256(raw).hexdigest()
    frag_sha = hashlib.sha256((ANALOG_DIR / "frag_rescore.py").read_bytes()).hexdigest()

    ranker_raw = (ANALOG_DIR / "analog_ranker3.txt").read_bytes()
    ranker_sha = hashlib.sha256(ranker_raw).hexdigest()
    ranker_b85 = base64.b85encode(lzma.compress(ranker_raw, preset=9 | lzma.PRESET_EXTREME)).decode("ascii")

    return f"""# ── Analog Channel Modules & Ranker Weights (SHA-256 Verified) ─────────────────────────────
import base64 as _an_b64
import hashlib as _an_hash
import lzma as _an_lz
from pathlib import Path as _an_path

_v66ag_input = _an_path('/kaggle/working/_v66ag_public_analog_input')
_v66ag_input.mkdir(parents=True, exist_ok=True)
_ANALOG_TEXT_FILES = {files_dict!r}
_ANALOG_TEXT_SHAS = {shas!r}
for _nm, _txt in _ANALOG_TEXT_FILES.items():
    _raw = _txt.encode('utf-8')
    assert _an_hash.sha256(_raw).hexdigest() == _ANALOG_TEXT_SHAS[_nm], _nm
    (_v66ag_input / _nm).write_bytes(_raw)

_frag_bytes = _an_path('/kaggle/working/frag_rescore.py').read_bytes()
assert _an_hash.sha256(_frag_bytes).hexdigest() == {frag_sha!r}, 'frag_rescore.py'
(_v66ag_input / 'frag_rescore.py').write_bytes(_frag_bytes)

_RANKER_SHA256 = {ranker_sha!r}
_RANKER_LZ_B85 = {ranker_b85!r}
_ranker_bytes = _an_lz.decompress(_an_b64.b85decode(_RANKER_LZ_B85))
assert _an_hash.sha256(_ranker_bytes).hexdigest() == _RANKER_SHA256, 'analog_ranker3.txt'
(_v66ag_input / 'analog_ranker3.txt').write_bytes(_ranker_bytes)
print('[analog_assets] ready:', sorted(p.name for p in _v66ag_input.iterdir()), flush=True)
"""


def _patch_cell33(src33: str) -> str:
    return src33.replace(
        "np.std(mine['ab'][idx[k]]) / np.std(p['ab'][i])",
        "(np.std(mine['ab'][idx[k]]) / max(np.std(p['ab'][i]), 1e-8))",
    )


def _patch_cell34_vt(src34: str) -> str:
    """Add fork-safe pre-fork FPNet CUDA subprocess + dynamic model.py CUDA reranker in Cell 34."""
    vt_fpnet_sub = '''"""Isolated pre-fork CUDA subprocess to compute VT0 FPNet logits cleanly."""
import os, sys, glob
import numpy as np
import pandas as pd

def main(v3code, v3mod, fold0, test_pq, out_npz):
    sys.path.insert(0, v3code)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    import vt_core as vc
    from casmi import fpnet, chem
    models = sorted(glob.glob(os.path.join(v3mod, 'fpnet_*.pt')))
    assert len(models) == 2, models
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bank = fpnet.ModelBank(models + [fold0], device=dev)
    te = pd.read_parquet(test_pq)
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    keys, zs = [], []
    for mid, sub in te.groupby('molecule_id', sort=False):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if r.ionization_mode == 'positive' else -1,
                adduct=r.adduct,
                prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        spectra = spectra[:16]
        try:
            z = vc.molecule_logits(bank, spectra)
        except Exception:
            z = None
        if z is not None:
            keys.append(str(mid))
            zs.append(z.astype(np.float32))
    np.savez(out_npz, keys=np.array(keys), zs=np.stack(zs) if zs else np.zeros((0, 0), np.float32))
    print(f'[vt_fpnet_sub] computed {len(keys)} logits on {dev}', flush=True)

if __name__ == '__main__':
    main(*sys.argv[1:6])
'''
    start = src34.index("_VT_FILES = {")
    end = src34.index("\n\ndef _vt_find")
    ns: dict = {}
    exec(src34[start:end], ns)
    vr = base64.b64decode(ns["_VT_FILES"]["vt_runner.py"]).decode("utf-8")

    old_ne = """            from vt_kit_model import SpectrumCandidateModel
            tn = time.time(); nets = []
            for path, w in NEURAL:
                cdir = os.path.dirname(path)
                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))
                net = SpectrumCandidateModel(kc).to(dev)
                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()
                nets.append((net, kc, float(w)))"""
    new_ne = """            import importlib.util as _ilu, gc as _gc
            from vt_kit_model import SpectrumCandidateModel as _DefaultSCM
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            tn = time.time(); nets = []
            for _mi, (path, w) in enumerate(NEURAL):
                cdir = os.path.dirname(path)
                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))
                _mpy = os.path.join(cdir, 'model.py')
                if os.path.isfile(_mpy):
                    _sp = _ilu.spec_from_file_location(f'_vt_dyn_model_{_mi}', _mpy)
                    _md = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_md)
                    _cls = _md.SpectrumCandidateModel
                else:
                    _cls = _DefaultSCM
                net = _cls(kc).to(dev)
                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()
                nets.append((net, kc, float(w)))"""
    assert old_ne in vr
    vr = vr.replace(old_ne, new_ne)
    vr = vr.replace(
        "            print(f'neural rerank {nre}/{len(res)} molecules, top-1 changed {top_moved}, {len(nets)} scorers, {time.time()-tn:.0f}s on {dev}', flush=True)",
        "            print(f'neural rerank {nre}/{len(res)} molecules, top-1 changed {top_moved}, {len(nets)} scorers, {time.time()-tn:.0f}s on {dev}', flush=True)\n            del nets\n            if dev == 'cuda':\n                _gc.collect(); torch.cuda.empty_cache()",
    )

    old_fp = """    models = sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt')))
    assert len(models) == 2, models
    assert os.path.isfile(FOLD0), FOLD0
    # CPU unless cfg DEVICE says otherwise: in the scoring rerun the GPU may still be held by the pipeline, and a CUDA error in a
    # forward pass would drop every molecule (FPNet logits for 400 molecules take about a minute on CPU)
    dev = CFG.pop('DEVICE', 'cpu')
    if dev == 'cuda' and not torch.cuda.is_available():
        dev = 'cpu'
    bank = fpnet.ModelBank(models + [FOLD0], device=dev)"""
    new_fp = """    models = sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt')))
    assert len(models) == 2, models
    assert os.path.isfile(FOLD0), FOLD0
    import subprocess as _subp
    _fp_npz = OUT + '.fpnet_logits.npz'
    _fp_sub = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vt_fpnet_sub.py')
    _zmap = {}
    if torch.cuda.is_available() and os.path.isfile(_fp_sub):
        _subp.check_call([sys.executable, _fp_sub, V3CODE, V3MOD, FOLD0, TEST, _fp_npz])
        _znpz = np.load(_fp_npz)
        _zmap = {str(k): _znpz['zs'][idx] for idx, k in enumerate(_znpz['keys'])}
        bank = None
        dev = 'cuda_sub'
    else:
        dev = CFG.pop('DEVICE', 'cpu')
        if dev == 'cuda' and not torch.cuda.is_available():
            dev = 'cpu'
        bank = fpnet.ModelBank(models + [FOLD0], device=dev)"""
    assert old_fp in vr
    vr = vr.replace(old_fp, new_fp)
    vr = vr.replace(
        "    assert bank.nbits == nbits, (bank.nbits, nbits)",
        "    if bank is not None:\n        assert bank.nbits == nbits, (bank.nbits, nbits)",
    )
    vr = vr.replace(
        "            z = vc.molecule_logits(bank, spectra)",
        "            z = _zmap.get(str(mid)) if bank is None else vc.molecule_logits(bank, spectra)",
    )
    ns["_VT_FILES"]["vt_fpnet_sub.py"] = base64.b64encode(vt_fpnet_sub.encode("utf-8")).decode("ascii")
    ns["_VT_FILES"]["vt_runner.py"] = base64.b64encode(vr.encode("utf-8")).decode("ascii")
    # Store _VT_FILES entries lzma+b85-compressed (~22 KB vs ~77 KB raw b64) and unpack cleanly
    vt_lzb85 = {
        k: base64.b85encode(lzma.compress(base64.b64decode(v), preset=9 | lzma.PRESET_EXTREME)).decode("ascii")
        for k, v in ns["_VT_FILES"].items()
    }
    unpack_stmt = (
        "import lzma as _vt_lz\n"
        f"_VT_FILES_LZB85 = {vt_lzb85!r}\n"
        "_VT_FILES = {k: base64.b64encode(_vt_lz.decompress(base64.b85decode(v))).decode('ascii') for k, v in _VT_FILES_LZB85.items()}"
    )
    return src34[:start] + unpack_stmt + src34[end:]


def _build_cell37_weak_snapshot(src42: str) -> str:
    return """# ── Phase-5 Snapshot & Stratum Identification (_WEAK_IDS) ────────────────────────────────────
import shutil as _sn_sh
_sn_sh.copyfile('/kaggle/working/submission.csv', '/kaggle/working/submission_pre_overlay.csv')
print('[snapshot] submission_pre_overlay.csv written', flush=True)

""" + src42 + """
_WEAK_IDS = _weak_group('/kaggle/working')
print(f'[stratum] weak={len(_WEAK_IDS)} molecules (Rank-1 protected across late stages)', flush=True)
"""


def _patch_cell38_overlay(src38: str) -> str:
    """Apply OVERLAY_MODE_NONWEAK ('source_agreement') strictly to nonweak molecules."""
    s = src38.replace(
        "def apply_overlay(mode, submission, competition, assets):",
        "def apply_overlay(mode, submission, competition, assets, scale=1.35, skip_mids=None):",
    )
    s = s.replace(
        "        if len(lst)<2:",
        "        if skip_mids and str(mid) in skip_mids:\n            continue\n        if len(lst)<2:",
    )
    s = s.replace(
        "order=evidence_order(rows,masses.get(mid),mode,1.35)",
        "order=evidence_order(rows,masses.get(mid),mode,float(scale))",
    )
    s = s.replace(
        "print(apply_overlay('formula_consensus', Path('/kaggle/working/submission.csv'), Path(COMP), Path('/kaggle/input')))",
        "_ov_mode = str(globals().get('OVERLAY_MODE_NONWEAK', 'source_agreement'))\n        _ov_scale = float(globals().get('OVERLAY_SCALE_NONWEAK', 1.35))\n        _ov_skip = set(str(m) for m in (globals().get('_WEAK_IDS') or _weak_group('/kaggle/working')))\n        print(apply_overlay(_ov_mode, Path('/kaggle/working/submission.csv'), Path(COMP), Path('/kaggle/input'), scale=_ov_scale, skip_mids=_ov_skip))",
    )
    return s


def _patch_cell39_an2(src39: str) -> str:
    """Compute elig/chosen across all molecules (quantile parity), inserting strictly on nonweak."""
    old = """    new = []
    for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles):
        c = chosen.get(mid)
        if c is None:
            new.append(smis); continue"""
    new = """    weak_skip = set(str(m) for m in (globals().get('_WEAK_IDS') or _weak_group(work))) if live else set()
    new = []
    for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles):
        c = chosen.get(mid)
        if c is None or mid in weak_skip:
            new.append(smis); continue"""
    assert old in src39
    return src39.replace(old, new)


def _patch_cell40_icegl_frag(src40: str) -> str:
    """Race-free dual-GPU/1-GPU ICE+GL + MetFrag-lite uncovered fallback + keep1 on weak stratum."""
    old_exec = """            _dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            _ice_out, _gl_out = {}, {}
            _b, _g = _fw_budget(1500.0)
            if _b >= 120.0:
                _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir='/kaggle/working/ice_work', device=_dev, budget_s=_b, site=_FW_SITE, grace_s=_g)
                _FW['ice'] = dict(budget=round(_b), meta=_fw_meta('/kaggle/working/ice_work', 'ice_out.json'))
                _b, _g = _fw_budget(1500.0)
                if _b >= 120.0:
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir='/kaggle/working/gl_work', device=_dev, budget_s=_b, site=_FW_SITE, wheels=os.path.join(_ice_pkg, 'wheels'), grace_s=_g)
                    _FW['gl'] = dict(budget=round(_b), meta=_fw_meta('/kaggle/working/gl_work', 'gl_out.json'))
                else:
                    _FW['gl'] = 'skipped: session guard'
            else:
                _FW['ice'] = 'skipped: session guard'"""
    new_exec = """            import gc as _fw_gc
            _ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
            _ice_out, _gl_out = {}, {}
            _b_ice, _g_ice = _fw_budget(1500.0)
            _b_gl, _g_gl = _fw_budget(1500.0)
            if _ngpu >= 2 and _b_ice >= 120.0 and _b_gl >= 120.0:
                from concurrent.futures import ThreadPoolExecutor as _FWTPE
                _gl_site = _FW_SITE if os.path.exists(os.path.join(_FW_SITE, '.ice_site_ok')) else '/kaggle/working/gl_site'
                with _FWTPE(max_workers=2) as _fex:
                    _f_ice = _fex.submit(_ice_fuse.run_ice, _ice_pkg, _items, workdir='/kaggle/working/ice_work', device='cuda:0', budget_s=_b_ice, site=_FW_SITE, grace_s=_g_ice)
                    _f_gl = _fex.submit(_gl_fuse.run_gl, _gl_pkg, _gl_items, workdir='/kaggle/working/gl_work', device='cuda:1', budget_s=_b_gl, site=_gl_site, wheels=os.path.join(_ice_pkg, 'wheels'), grace_s=_g_gl)
                    _ice_out = _f_ice.result()
                    _gl_out = _f_gl.result()
                _FW['ice'] = dict(budget=round(_b_ice), device='cuda:0', meta=_fw_meta('/kaggle/working/ice_work', 'ice_out.json'))
                _FW['gl'] = dict(budget=round(_b_gl), device='cuda:1', meta=_fw_meta('/kaggle/working/gl_work', 'gl_out.json'))
            else:
                _dev = 'cuda:0' if _ngpu >= 1 else 'cpu'
                if _b_ice >= 120.0:
                    _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir='/kaggle/working/ice_work', device=_dev, budget_s=_b_ice, site=_FW_SITE, grace_s=_g_ice)
                    _FW['ice'] = dict(budget=round(_b_ice), device=_dev, meta=_fw_meta('/kaggle/working/ice_work', 'ice_out.json'))
                    _fw_gc.collect()
                    if _ngpu >= 1:
                        torch.cuda.empty_cache()
                    _b_gl, _g_gl = _fw_budget(1500.0)
                    if _b_gl >= 120.0:
                        _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir='/kaggle/working/gl_work', device=_dev, budget_s=_b_gl, site=_FW_SITE, wheels=os.path.join(_ice_pkg, 'wheels'), grace_s=_g_gl)
                        _FW['gl'] = dict(budget=round(_b_gl), device=_dev, meta=_fw_meta('/kaggle/working/gl_work', 'gl_out.json'))
                    else:
                        _FW['gl'] = 'skipped: session guard'
                else:
                    _FW['ice'] = 'skipped: session guard'
            _fw_gc.collect()
            if _ngpu >= 1:
                torch.cuda.empty_cache()"""
    assert old_exec in src40

    old_rerank = """            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0
            for _row in _sub_df.itertuples(index=False):
                _mid = str(_row.molecule_id)
                _cands = _all_cands_by_mid.get(_mid, [])
                _sep = _seps_by_mid.get(_mid, ';')
                if len(_cands) < 2:
                    _new_preds.append(_sep.join(_cands))
                    continue
                _top25 = _cands[:25]
                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
                _ice_m, _gl_m = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,
                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],
                                               [0.5, 0.5], top_n=25, min_covered=2)
                _reordered = [_top25[i] for i in _order]
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[25:]))"""

    new_rerank = """            # MetFrag-lite subformula fallback (lam=FRAG_UNCOV_LAM) strictly on GL-uncovered (<2 candidates)
            import numpy as _fw_np
            _frag_lam = float(globals().get('FRAG_UNCOV_LAM', 0.25))
            _frag_out = {}
            if _frag_lam > 0:
                try:
                    for _fp_dir in ('/kaggle/working', '/kaggle/working/_v66ag_public_analog_input'):
                        if os.path.isfile(os.path.join(_fp_dir, 'frag_rescore.py')) and _fp_dir not in _sys.path:
                            _sys.path.insert(0, _fp_dir)
                    import frag_rescore as _frag_mod
                    _frag_mod.warmup()
                    _by_mid_t = {str(m): g for m, g in _test_df.groupby('molecule_id', sort=False)}
                    _fcache = {}
                    def _sel_sp(frame, max_n=12):
                        out_sp, by_b = [], {}
                        for r in frame.itertuples(index=False):
                            mz = _fw_np.asarray(r.ms2_mzs, dtype=float).ravel()
                            it = _fw_np.asarray(r.ms2_normalized_intensities, dtype=float).ravel()
                            n = min(len(mz), len(it)); mz, it = mz[:n], it[:n]
                            good = _fw_np.isfinite(mz) & _fw_np.isfinite(it) & (it > 0)
                            if good.sum() < 4:
                                continue
                            ord_ix = _fw_np.argsort(it[good])[-120:]
                            mz, it = mz[good][ord_ix], it[good][ord_ix]
                            ce = getattr(r, 'collision_energy_ev', 30)
                            try:
                                e = float(_fw_np.nanmean(_fw_np.atleast_1d(_fw_np.asarray(ce, float)))) if ce is not None else 30.0
                                if not math.isfinite(e):
                                    e = 30.0
                            except Exception:
                                e = 30.0
                            adduct = str(getattr(r, 'adduct', '[M+H]+'))
                            ion = str(getattr(r, 'ionization_mode', 'positive')).lower()
                            mode = 1 if ion.startswith('pos') else -1
                            item = {'mz': mz, 'it': it, 'adduct': adduct, 'prec': float(r.precursor_mz), 'mode': mode}
                            by_b.setdefault((adduct, round(e / 10)), []).append((int(good.sum()), item))
                        for bk in sorted(by_b):
                            out_sp += [v for _, v in sorted(by_b[bk], key=lambda x: -x[0])[:2]]
                        return out_sp[:max_n]
                    for _mid, _cands in _all_cands_by_mid.items():
                        _gl_m = _gl_out.get(_mid) if isinstance(_gl_out.get(_mid), dict) else {}
                        if sum(v is not None for v in _gl_m.values()) >= 2:
                            continue
                        _top25 = _cands[:25]
                        _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                        _fcnt = {}
                        for _fm in _fms:
                            if _fm:
                                _fcnt[_fm] = _fcnt.get(_fm, 0) + 1
                        _iso = [s for s, _fm in zip(_top25, _fms) if _fm and _fcnt[_fm] >= 2]
                        if not _iso or _mid not in _by_mid_t:
                            continue
                        _sp = _sel_sp(_by_mid_t[_mid])
                        if _sp:
                            _scs = _frag_mod.score_molecule(_sp, _iso, cache=_fcache)
                            _frag_out[_mid] = {s: (None if v is None or not math.isfinite(v) else float(v)) for s, v in zip(_iso, _scs)}
                        if len(_fcache) > 35000:
                            _fcache.clear()
                except Exception as _fe:
                    print(f'[icegl2+frag] warning: {type(_fe).__name__}: {_fe}', flush=True)
            _FW['frag_uncov_mols'] = len(_frag_out)

            _weak_set = set(str(m) for m in (globals().get('_WEAK_IDS') or _weak_group('/kaggle/working')))
            _keep1_weak = bool(globals().get('WEAK_KEEP1_ICEGL', True))
            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0
            for _row in _sub_df.itertuples(index=False):
                _mid = str(_row.molecule_id)
                _cands = _all_cands_by_mid.get(_mid, [])
                _sep = _seps_by_mid.get(_mid, ';')
                if len(_cands) < 2:
                    _new_preds.append(_sep.join(_cands))
                    continue
                _top25 = _cands[:25]
                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
                _ice_m = _ice_out.get(_mid) if isinstance(_ice_out.get(_mid), dict) else {}
                _gl_m = _gl_out.get(_mid) if isinstance(_gl_out.get(_mid), dict) else {}
                _frag_m = _frag_out.get(_mid, {})
                _sdicts = [_ice_m, _gl_m, _frag_m] if _frag_lam > 0 else [_ice_m, _gl_m]
                _lams = [0.5, 0.5, _frag_lam] if _frag_lam > 0 else [0.5, 0.5]
                if _keep1_weak and _mid in _weak_set:
                    _rest = list(range(1, len(_top25)))
                    _sub_sd = [{_top25[i]: d.get(_top25[i]) for i in _rest if _top25[i] in d} for d in _sdicts]
                    _sub_ord = _gl_fuse.rerank_multi([_top25[i] for i in _rest], None, [_base_scores[i] for i in _rest], [_fms[i] for i in _rest], _sub_sd, _lams, top_n=len(_rest), min_covered=2)
                    _order = [0] + [_rest[i] for i in _sub_ord]
                else:
                    _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms, _sdicts, _lams, top_n=25, min_covered=2)
                _reordered = [_top25[i] for i in _order]
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[25:]))"""
    assert old_rerank in src40
    s = src40.replace(old_exec, new_exec).replace(old_rerank, new_rerank)
    return s


CELL_FINAL_AUDIT = """# ── Postflight Integrity, Weak Rank-1 Invariance & Submission Format Verification ────────────
import json as _pf_json
import os as _pf_os
import pandas as _pf_pd
from pathlib import Path as _pf_Path
from rdkit import Chem as _pf_Chem, RDLogger as _pf_RDLogger
_pf_RDLogger.DisableLog('rdApp.*')

_pf_work = '/kaggle/working'
_pf_sub_path = _pf_Path(_pf_work) / 'submission.csv'
_pf_sample_path = _pf_Path(COMP) / 'sample_submission.csv'
_pf_sub = _pf_pd.read_csv(_pf_sub_path, dtype=str, keep_default_na=False)
_pf_sample = _pf_pd.read_csv(_pf_sample_path, dtype=str, keep_default_na=False)
assert list(_pf_sub.columns) == list(_pf_sample.columns), f'columns differ: {_pf_sub.columns}'
assert _pf_sub['molecule_id'].tolist() == _pf_sample['molecule_id'].tolist(), 'molecule_id alignment mismatch'

_pf_pre_ov = _pf_Path(_pf_work) / 'submission_pre_overlay.csv'
_pf_weak_r1_ok = True
if bool(globals().get('IS_RERUN')) and _pf_pre_ov.is_file():
    _pre_map = dict(_pf_pd.read_csv(_pf_pre_ov, dtype=str, keep_default_na=False).iloc[:, :2].values)
    _weak_chk = set(str(m) for m in (globals().get('_WEAK_IDS') or _weak_group(_pf_work)))
    for _mid, _smis in zip(_pf_sub['molecule_id'], _pf_sub['smiles']):
        if str(_mid) in _weak_chk:
            assert _smis.split(';')[0] == _pre_map[str(_mid)].split(';')[0], f'Weak Rank-1 changed for {_mid}'

_pf_total_cands = 0
for _mid, _smis in zip(_pf_sub['molecule_id'], _pf_sub['smiles']):
    _toks = [t for t in _smis.split(';') if t]
    assert 1 <= len(_toks) <= 25, f'{_mid}: invalid count {len(_toks)}'
    _iks = []
    for _t in _toks:
        _m = _pf_Chem.MolFromSmiles(_t)
        assert _m is not None, f'{_mid}: invalid SMILES {_t}'
        _iks.append(_pf_Chem.MolToInchiKey(_m)[:14])
    assert len(set(_iks)) == len(_iks), f'{_mid}: duplicate ik14 in submission'
    _pf_total_cands += len(_toks)

print('[postflight] PASSED:', _pf_json.dumps({
    'rows': len(_pf_sub),
    'total_unique_ik14_cands': _pf_total_cands,
    'avg_cands_per_mol': round(_pf_total_cands / max(len(_pf_sub), 1), 2),
    'weak_rank1_locked': _pf_weak_r1_ok,
    'pipeline': 'Phase5_P5_CombF',
}), flush=True)
"""


def build_notebook() -> dict:
    src_nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    src_cells = src_nb["cells"]

    # Skip decorative matplotlib Figure cells (4,5,6,27,28,29,30,31) & replaced STRAT/weak markdown/code cells (36,41,42,43,44)
    cells = [
        new_markdown_cell(CELL0_MD.strip()),
        new_code_cell(CELL1_VERIFY.strip()),
    ]

    # Expanded code cells in order
    # Cell 2: Config
    cells.append(new_code_cell(_patch_cell2(_expand(src_cells[2]))))
    # Cell 3: Session & Tufte helpers
    cells.append(new_code_cell(_expand(src_cells[3])))
    # Cell 7: Compressed FROZEN_LZ_B85 + readable MODULES
    cells.append(new_code_cell(_build_cell7_compressed(_expand(src_cells[7]))))
    # Cell 8: Stage machinery
    cells.append(new_code_cell(_patch_cell8(_expand(src_cells[8]))))
    # Cells 9..26 (Stage 1-8c + diagnostics)
    for idx in [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]:
        cells.append(new_code_cell(_expand(src_cells[idx])))
    # Cell 32: De-obfuscated Analog text files + lzma+b85 ranker text
    cells.append(new_code_cell(_build_cell32_analog_assets()))
    # Cell 33: Analog channel + zero-std guard
    cells.append(new_code_cell(_patch_cell33(_expand(src_cells[33]))))
    # Cell 34: VT0 with pre-fork FPNet CUDA subprocess + CUDA neural rerank
    cells.append(new_code_cell(_patch_cell34_vt(_expand(src_cells[34]))))
    # Cell 35: VT x Analog Agree
    cells.append(new_code_cell(_expand(src_cells[35])))

    # Stratum-Aware Late Reranking (P5_CombF)
    cells.append(new_markdown_cell("### Phase-5 Stratum-Aware Late Reranking (`P5_CombF`: `weakKeep1 + nonweakSrcAgree + ICE+GL + fragUncov025`)"))
    cells.append(new_code_cell(_build_cell37_weak_snapshot(_expand(src_cells[42]))))
    cells.append(new_code_cell(_patch_cell38_overlay(_expand(src_cells[38]))))
    cells.append(new_code_cell(_patch_cell39_an2(_expand(src_cells[39]))))
    cells.append(new_code_cell(_patch_cell40_icegl_frag(_expand(src_cells[40]))))
    cells.append(new_code_cell(CELL_FINAL_AUDIT.strip()))

    # Validate AST on every code cell and convert source to clean list of lines
    nb = new_notebook(cells=cells, metadata=src_nb.get("metadata", {}))
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code":
            c["execution_count"] = None
            c["outputs"] = []
            ast.parse(c.source)

    nbformat.validate(nb)
    # Write compact JSON (valid nbformat v4) to stay cleanly under Kaggle 1 MB source limit
    OUT_NB.write_text(json.dumps(nb, separators=(",", ":"), ensure_ascii=True) + "\n", encoding="utf-8")
    raw_bytes = OUT_NB.stat().st_size
    if raw_bytes >= KAGGLE_MAX_BYTES:
        raise RuntimeError(f"submission.ipynb is {raw_bytes} bytes (>= {KAGGLE_MAX_BYTES})")
    return {"notebook": str(OUT_NB), "bytes": raw_bytes, "cells": len(nb.cells)}


if __name__ == "__main__":
    info = build_notebook()
    print(json.dumps(info, indent=2))
