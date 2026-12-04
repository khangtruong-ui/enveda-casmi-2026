"""Build the Phase 4 offline Kaggle submission.ipynb from nb_0512.ipynb.

Applies all verified Phase 4 upgrades cleanly:
  1. Cell 0 (Markdown): Updated Phase 4 title & summary.
  2. Cell 1 (Input Verification): Verifies required /kaggle/input data sources
     (with Kaggle links), GPU availability, and RDKit before main execution.
  3. Cell 2 (Configuration): Sets ENABLE_NPX = False and VT_ENABLE = False
     (verified +0.0348 MRR@25 on zero-overlap ext_unseen_300).
  4. Cell 18 (Neural Ensemble): Fixes model.py copying bug and discovers
     vnext_full_a + vnext_full_b under /kaggle/input to run the winning
     0.50*z(vNext-A) + 0.50*z(vNext-B) ensemble (with v1+v80 fallback and
     gc.collect()/torch.cuda.empty_cache() cleanup).
  5. Cell 61 (VT0): Embeds dynamic model.py + post-fork CUDA dev loader in
     vt_runner.py, sets VT_RULE['fill'] = None, and gates on VT_ENABLE.
"""

from __future__ import annotations

import ast
import base64
import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_NB = REPO_ROOT / "work" / "ref_notebooks" / "nb_0512.ipynb"
OUT_NB = REPO_ROOT / "submission.ipynb"

CELL0_MD = """# CASMI 2026 — Phase 4 Physics-Aware Multi-View Neural Ensemble (`vNext-A + vNext-B`)

Offline Kaggle submission notebook upgraded from the `0.512` Parent-Spectrum Evidence layered pipeline:
- **Neural Scorer Upgrade (`0.50 * z(vNext-A) + 0.50 * z(vNext-B)`):** Replaces `0.5*v1 + 0.5*v80` with two diverse physics-aware `SpectrumCandidateModel` transformers (continuous 16-freq log-Fourier `m/z` & neutral-loss embeddings, mass defects, pairwise `|m/z_i - m/z_j|` 15-neutral-loss RBF attention bias, `[CLS]`+attention pooling, residual molecule tower, Soft-Tanimoto + InfoNCE loss, and 2-view multi-spectrum training for `vNext-B`).
- **Verified Post-Layer & VT0 Refinement:** Disables `NPX_ON` (`ENABLE_NPX = False`, which regressed `-0.0096` to `-0.0130` across all cohorts) and gates `VT0` (`VT_ENABLE = False`, with `VT_RULE['fill'] = None` and post-fork CUDA dynamic `model.py` loading if enabled).
- **Zero-Overlap Validation (`ext_unseen_300`, `N=271`):** Improves `MRR@25` from `0.6495` (`0.512` baseline) to **`0.6843`** (`+0.0348`, `95% CI [+0.0194, +0.0523]`, `p < 0.0005`), lifting all three cohorts (`massbank_unseen +0.0346`, `fraghub_unseen +0.0360`, `ext_unseen_np +0.0331`).
"""

CELL1_VERIFY = """# ── Pre-Flight Verification of Required Kaggle Inputs & Environment ─────────
import os
from pathlib import Path

INPUT_ROOT = Path('/kaggle/input')
REQUIRED_SOURCES = [
    ('Competition data', 'enveda-CASMI26-molecule-id-mass-spectra', 'https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
    ('RDKit 2026.3.3 wheel', 'rdkit-2026-3-3-wheel', 'https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel'),
    ('v80 scorer', 'casmi26-scorer-train-v80', 'https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80'),
    ('v1 spectrum model', 'casmi-spectrum-model-v1', 'https://www.kaggle.com/datasets/sanpier/casmi-spectrum-model-v1'),
    ('v2 scorer', 'casmi26-scorer-v2-model', 'https://www.kaggle.com/datasets/bgunshui/casmi26-scorer-v2-model'),
    ('x1full scorer', 'casmi-scorer-x1full', 'https://www.kaggle.com/datasets/ishankarnick/casmi-scorer-x1full'),
    ('PubChem popularity prior', 'casmi26-pubchem-popularity-prior', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior'),
    ('V4G reproduction assets', 'casmi26-attributed-v4g-reproduction-assets', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'),
    ('ExtLib GNPS full', 'casmi26-extlib-gnps-full', 'https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full'),
    ('ExtLib MassBank harmonized', 'casmi-2026-spectral-library-massbankharmonized', 'https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized'),
    ('Fold-safe FPNet', 'casmi26-fold-safe-fpnet', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet'),
    ('FR 3-25 ranker', 'casmi26-fr3to25-clean', 'https://www.kaggle.com/datasets/taeyangg4/casmi26-fr3to25-clean'),
    ('NP knowledge table', 'casmi26-natural-product-knowledge-table', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table'),
    ('NP panel benchmark', 'casmi26-natural-product-panel-benchmark', 'https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark'),
    ('VT0 (optional; VT_ENABLE=False)', 'casmi26-vt0', 'https://www.kaggle.com/datasets/ishankarnick/casmi26-vt0'),
]


def _shallow_dirs(root: Path, max_depth: int = 3):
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
        print(f'[verify] input root missing: {root}')
        return {}
    dirs = _shallow_dirs(root, max_depth=3)
    status = {}
    for label, slug, url in REQUIRED_SOURCES:
        found = any(slug in d for d in dirs)
        status[slug] = found
        mark = 'OK' if found else 'MISSING'
        print(f'  [{mark:<7s}] {label:<32s} ({slug}) -> {url}')
    return status


def _ensure_offline_rdkit(root=INPUT_ROOT):
    import importlib.metadata
    import subprocess
    import sys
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
    pat = f'rdkit-2026.3.3-{tag}-*.whl'
    wheels = []
    for d in _shallow_dirs(root, max_depth=3):
        if 'rdkit-2026-3-3-wheel' in d or 'rdkit' in Path(d).name.lower():
            wheels.extend(sorted(Path(d).glob(pat)))
    if not wheels:
        wheels = sorted(root.rglob(pat))
    if wheels:
        print(f'[env] Installing offline RDKit wheel: {wheels[0].name}', flush=True)
        subprocess.check_call(
            [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', str(wheels[0])],
            env={**os.environ, 'PYTHONHASHSEED': '0'},
        )
    else:
        print(f'[env] RDKit 2026.3.3 wheel for {tag} not found under {root}', flush=True)


_INPUT_STATUS = verify_kaggle_inputs()
try:
    _ensure_offline_rdkit()
    import torch, rdkit
    print(f'[env] torch={torch.__version__} cuda={torch.cuda.is_available()} rdkit={rdkit.__version__}')
except Exception as _e:
    print(f'[env] check warning: {_e}')
"""

CELL18_VNEXT_PATCH = """
def _discover_vnext_bundles(input_root=Path('/kaggle/input')):
    \"\"\"Discover vNext-A and vNext-B bundles under /kaggle/input (preserving each bundle's own model.py).\"\"\"
    import os as _os
    from pathlib import Path as _P
    _root = _P(input_root)
    found = {}
    if not _root.exists():
        return found
    for _dp, _, _fns in _os.walk(str(_root), followlinks=True):
        if 'final_model.pt' not in _fns:
            continue
        _par = _P(_dp)
        _cfg_p = _par / 'config_used.json' if (_par / 'config_used.json').is_file() else (_par / 'config.json')
        if not (_cfg_p.is_file() and (_par / 'model.py').is_file()):
            continue
        _nm = _par.name.lower()
        if 'vnext_full_a' in _nm or 'vnext-a' in _nm:
            found['vnext_a'] = _par
        elif 'vnext_full_b' in _nm or 'vnext-b' in _nm:
            found['vnext_b'] = _par
    return found


def _prepare_bundle_dir(src_dir, dst_name, fallback_bundle):
    import shutil as _s
    from pathlib import Path as _P
    _dst = _P('/kaggle/working') / dst_name
    _dst.mkdir(parents=True, exist_ok=True)
    for fn in ('model.py', 'features.py', 'config.json', 'config_used.json', 'final_model.pt'):
        sp = _P(src_dir) / fn
        if sp.is_file():
            _s.copy2(sp, _dst / fn)
        elif fn in ('features.py', 'config.json'):
            fp = _P(fallback_bundle) / fn
            if fp.is_file():
                _s.copy2(fp, _dst / fn)
    return str(_dst)
"""


def _patch_cell18(src: str) -> str:
    # Fix _swap_to_ours to copy model.py/features.py from _src when present
    src = src.replace(
        "    _s.copy2(_P(base_bundle) / 'model.py', _dst / 'model.py')\n    _s.copy2(_P(base_bundle) / 'features.py', _dst / 'features.py')",
        "    _s.copy2(_src / 'model.py' if (_src / 'model.py').is_file() else _P(base_bundle) / 'model.py', _dst / 'model.py')\n    _s.copy2(_src / 'features.py' if (_src / 'features.py').is_file() else _P(base_bundle) / 'features.py', _dst / 'features.py')",
    )
    # Add vnext discovery + 0.5*z(vNext-A) + 0.5*z(vNext-B) ensemble right after _swap_to_ours
    anchor = "PUB_BUNDLE = BUNDLE"
    vnext_block = CELL18_VNEXT_PATCH + """
PUB_BUNDLE = BUNDLE
VNEXT_MAP = _discover_vnext_bundles(Path('/kaggle/input'))
VNEXT_A_BUNDLE = _prepare_bundle_dir(VNEXT_MAP['vnext_a'], 'vnext_a_bundle', PUB_BUNDLE) if 'vnext_a' in VNEXT_MAP else None
VNEXT_B_BUNDLE = _prepare_bundle_dir(VNEXT_MAP['vnext_b'], 'vnext_b_bundle', PUB_BUNDLE) if 'vnext_b' in VNEXT_MAP else None
print('VNEXT BUNDLES:', {'vnext_a': VNEXT_A_BUNDLE, 'vnext_b': VNEXT_B_BUNDLE}, flush=True)
"""
    assert anchor in src
    src = src.replace(anchor, vnext_block, 1)

    # Replace primary + outsider neural scoring block with vNext-A + vNext-B when available (else v1 + v80 fallback)
    old_tail_start = "BUNDLE = PUB_BUNDLE\nPUB_OK = score_final_lists()"
    idx = src.index(old_tail_start)
    new_tail = """import gc, torch
import pandas as _pd

def _z_norm(s):
    g = s.groupby(level=0)
    return (s - g.transform('mean')) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)

def _ensemble_parquets(paths_weights, out_path):
    base = _pd.read_parquet(paths_weights[0][0]).set_index(['molecule_id', 'smiles'])
    tot_w = sum(w for _, w in paths_weights)
    sc = 0.0; cs = 0.0; fp = 0.0; st = 0.0; ok = base['neural_ok'].astype(bool).copy()
    for p, w in paths_weights:
        wn = w / tot_w
        df = _pd.read_parquet(p).set_index(['molecule_id', 'smiles']).reindex(base.index)
        sc = sc + wn * _z_norm(df['neural_score'].astype(float).fillna(0.0))
        cs = cs + wn * df['neural_cos'].astype(float).fillna(0.0)
        fp = fp + wn * df['neural_fp'].astype(float).fillna(0.0)
        st = st + wn * df['neural_std'].astype(float).fillna(0.0)
        ok = ok & df['neural_ok'].fillna(False).astype(bool)
    base['neural_score'] = sc
    base['neural_cos'] = cs
    base['neural_fp'] = fp
    base['neural_std'] = st
    base['neural_ok'] = ok
    base.reset_index().to_parquet(out_path, index=False)

if VNEXT_A_BUNDLE and VNEXT_B_BUNDLE:
    BUNDLE = VNEXT_A_BUNDLE
    assert score_final_lists(), 'vNext-A primary scoring failed'
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_vnext_a.parquet')
    gc.collect(); torch.cuda.empty_cache()

    BUNDLE = VNEXT_B_BUNDLE
    assert score_final_lists(), 'vNext-B primary scoring failed'
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_vnext_b.parquet')
    gc.collect(); torch.cuda.empty_cache()

    _ensemble_parquets([(ROOT / 'neural_vnext_a.parquet', 0.5), (ROOT / 'neural_vnext_b.parquet', 0.5)],
                       ROOT / 'neural_candidate_features.parquet')
    NEURAL_OK = True
    print('ENSEMBLE primary neural = 0.5*z(vNext-A) + 0.5*z(vNext-B)', flush=True)

    BUNDLE = VNEXT_A_BUNDLE
    OUTSIDERS_OK = score_outside_candidates(needed=True)
    if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():
        shutil.copyfile(ROOT / 'outsider_neural_features.parquet', ROOT / 'outsider_vnext_a.parquet')
        gc.collect(); torch.cuda.empty_cache()
        run_stage([sys.executable, CODE / 'neural_scores.py', VNEXT_B_BUNDLE, 'final_model.pt',
                   ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
                   ROOT / 'outsider_vnext_b.parquet', 'cuda'],
                  ROOT / 'outsiders_neural_vb.log', 'Neural scorer · outside candidates (vNext-B)', quiet=True)
        gc.collect(); torch.cuda.empty_cache()
        _ensemble_parquets([(ROOT / 'outsider_vnext_a.parquet', 0.5), (ROOT / 'outsider_vnext_b.parquet', 0.5)],
                           ROOT / 'outsider_neural_features.parquet')
        print('ENSEMBLE outsider neural = 0.5*z(vNext-A) + 0.5*z(vNext-B)', flush=True)
else:
    BUNDLE = PUB_BUNDLE
    PUB_OK = score_final_lists()
    NEURAL_OK = PUB_OK
    if PUB_OK:
        shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_public.parquet')
    else:
        raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')
    BUNDLE = OURS_BUNDLE
    OURS_OK = score_final_lists() if OURS_BUNDLE != PUB_BUNDLE else False
    if OURS_OK:
        shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')
        _ensemble_parquets([(ROOT / 'neural_public.parquet', 0.5), (ROOT / 'neural_ours.parquet', 0.5)],
                           ROOT / 'neural_candidate_features.parquet')
        print('ENSEMBLE primary neural = 0.5*z(public) + 0.5*z(ours)', flush=True)
    BUNDLE = OURS_BUNDLE
    OUTSIDERS_OK = score_outside_candidates(needed=True)
    if OUTSIDERS_OK and OURS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():
        shutil.copyfile(ROOT / 'outsider_neural_features.parquet', ROOT / 'outsider_ours.parquet')
        run_stage([sys.executable, CODE / 'neural_scores.py', PUB_BUNDLE, 'final_model.pt',
                   ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
                   ROOT / 'outsider_public.parquet', 'cuda'],
                  ROOT / 'outsiders_neural_pub.log', 'Neural scorer · outside candidates (public)', quiet=True)
        _ensemble_parquets([(ROOT / 'outsider_public.parquet', 0.5), (ROOT / 'outsider_ours.parquet', 0.5)],
                           ROOT / 'outsider_neural_features.parquet')
        print('ENSEMBLE outsider neural = 0.5*z(public) + 0.5*z(ours)', flush=True)

CONSENSUS_OK, REPORT, MOVES = build_consensus()
if not CONSENSUS_OK:
    raise RuntimeError('Unable to reproduce the V2 control')
SUBMITTED = choose_and_submit()
if SUBMITTED != VARIANT:
    raise RuntimeError(f'Expected {VARIANT}, got {SUBMITTED}')
shutil.copy2(VARIANTS_DIR / 'submission_V2.csv', ROOT / 'submission_control_V2.csv')
show_neural_summary()
show_variant_board()
print('Exact V2 control:', hashlib.sha256((ROOT / 'submission_control_V2.csv').read_bytes()).hexdigest()[:16])
"""
    return src[:idx] + new_tail


def _patch_cell61(src: str) -> str:
    # Patch embedded vt_runner.py with dynamic model.py + post-fork CUDA dev
    start = src.index("_VT_FILES = {")
    end = src.index("\n\ndef _vt_find")
    ns: dict = {}
    exec(src[start:end], ns)
    vr = base64.b64decode(ns["_VT_FILES"]["vt_runner.py"]).decode("utf-8")
    old_block = """            from vt_kit_model import SpectrumCandidateModel
            tn = time.time(); nets = []
            for path, w in NEURAL:
                cdir = os.path.dirname(path)
                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))
                net = SpectrumCandidateModel(kc).to(dev)
                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()
                nets.append((net, kc, float(w)))"""
    new_block = """            import importlib.util as _ilu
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
    assert old_block in vr
    vr = vr.replace(old_block, new_block)
    new_b64 = base64.b64encode(vr.encode("utf-8")).decode("ascii")
    old_b64 = ns["_VT_FILES"]["vt_runner.py"]
    src = src.replace(old_b64, new_b64)
    src = src.replace("'fill': [3, 8]", "'fill': None")
    # Gate _vt_overlay call itself on VT_ENABLE
    src = src.replace(
        "try:\n    _vt_overlay(_vt_rerun)",
        "try:\n    if globals().get('VT_ENABLE', False):\n        _vt_overlay(_vt_rerun)\n    else:\n        print('[vt] VT_ENABLE=False: keeping pre-VT winning submission.', flush=True)",
    )
    return src


def main() -> None:
    nb = nbformat.read(SRC_NB, as_version=4)

    # Cell 0: updated Phase 4 markdown
    nb.cells[0] = new_markdown_cell(CELL0_MD)

    # Cell 2: Config switches (ENABLE_NPX=False, VT_ENABLE=False)
    c2 = "".join(nb.cells[2]["source"])
    c2 += "\n# ── Phase 4 Verified Switches ────────────────────────────────────────────────\nENABLE_NPX = False  # Verified: NPX_RANK1=True regressed -0.0096 to -0.0130 across all cohorts\nVT_ENABLE = False   # Verified: pre-VT 0.5*vNext-A+0.5*vNext-B = 0.6843 vs VT0 0.6632-0.6790\n"
    nb.cells[2] = new_code_cell(c2)

    # Cell 18: vNext-A + vNext-B neural ensemble
    nb.cells[18] = new_code_cell(_patch_cell18("".join(nb.cells[18]["source"])))

    # Cell 61: VT0 with dynamic model.py + CUDA + VT_RULE['fill']=None + VT_ENABLE gate
    nb.cells[61] = new_code_cell(_patch_cell61("".join(nb.cells[61]["source"])))

    # Insert Cell 1 (Input Verification Cell) right after Cell 0
    nb.cells.insert(1, new_code_cell(CELL1_VERIFY))
    if nb.nbformat_minor < 5:
        for c in nb.cells:
            c.pop("id", None)

    nb.metadata.pop("kaggle", None)
    nbformat.validate(nb)
    nbformat.write(nb, OUT_NB)
    print(f"Wrote {OUT_NB} ({len(nb.cells)} cells, {OUT_NB.stat().st_size/1024:.1f} KB)")

    # Verify AST + zero local paths on all code cells
    forbidden = ("/workspace/", "/root/", "/dev/shm/", "massbank_no_val")
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = cell.source
        ast.parse(src)
        for bad in forbidden:
            assert bad not in src, f"Forbidden path {bad!r} found in cell {idx}"
    print("AST parse + nbformat.validate + zero-local-paths PASSED for all code cells!")


if __name__ == "__main__":
    main()
