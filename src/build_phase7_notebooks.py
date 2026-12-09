"""Phase 7: build the four hand-off notebooks (submission_1..4) from the public 0.531 notebook.

Why Phase 7 exists: the repo's 0.531 rebase scored 0.519 twice on the user's account. The Kaggle kernel
`khangtruong1108/submission` was missing 7 of the 23 dataset inputs, among them jnliang V7-CrossPhys,
V7-xinst, V9, V10 and V11 and ahmedberatozer ICEBERG and GLACIER, which are the e160 six-model fusion and
the swap's four voters. The pipeline degrades silently without them, and the old preflight cell only
reported. Every Phase 7 notebook therefore starts with a STRICT preflight that raises when an input is
missing, so a misconfigured kernel fails in its commit run instead of scoring low.

  submission_1  0.531 verbatim (swap arm a cap 15) + strict preflight              -> expect 0.531
  submission_2  + swap arm b cap 15 on ICE-covered non-weak lists (Phase 6 S2)     -> LB test of arm b
  submission_3  + own from-scratch vNext-A/B scorers in the primary neural ensemble -> LB test of vNext
  submission_4  submission_3 + arm b                                                -> combination

Usage:
    python -m src.build_phase7_notebooks --base phase6/base_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb \
        --meta phase6/base_0531/kernel-metadata.json --out-dir . --owner khangtruong1108 \
        --vnext-dataset khangtruong1108/casmi26-vnext-scorers-p7
"""
import argparse
import base64
import copy
import hashlib
import json
import lzma
import os
import re

from src.build_phase6_variants import patch_swap, swap_index

STRICT_PREFLIGHT = """# ── Phase 7 pre-flight (STRICT): every input this notebook needs must be attached ──────────────────
# The 0.531 pipeline degrades SILENTLY when a scorer dataset is missing (our first copy scored 0.519 instead of
# 0.531 for that reason). This cell raises in the commit run, so a missing input is caught before submitting.
REQUIRED_SOURCES = %r
def verify_kaggle_inputs(root='/kaggle/input', sources=REQUIRED_SOURCES):
    import os
    names = set()
    for dp, dns, fns in os.walk(root):
        if dp[len(root):].count(os.sep) >= 4:
            dns[:] = []
        names.update(n.lower() for n in dns)
        names.update(n.lower() for n in fns)
    missing = [s for s in sources if s.split('/')[-1].lower() not in names]
    print(f'[preflight] {len(sources) - len(missing)}/{len(sources)} sources found' + (f'; MISSING: {missing}' if missing else ''), flush=True)
    return missing
_pf_missing = verify_kaggle_inputs()
if _pf_missing:
    raise RuntimeError(f'[preflight] attach these inputs (Add Input) before running: {_pf_missing}')
"""

# Inserted into the (unpacked) dual-neural cell, after the 0.531 public+ours ensembles and before Stage 3 consensus.
VNEXT_BLOCK = '''
# ── Phase 7 (ours): own from-scratch vNext-A/B scorers join the primary neural ensemble ─────────────────────
# vNext-A/B: physics-aware peak transformers trained from scratch on train.parquet only (repo src/vnext_model.py,
# src/train_vnext_scorer.py). Same public bundle API (model.py/features.py/config.json), checkpoint 'vnext_model.pt'
# (named so that no other stage's 'final_model.pt' glob picks it up). Score = (1-W)*z(0.531 ensemble) + W/2*z(A) + W/2*z(B).
# Scoring rerun: any failure keeps the 0.531 ensemble unchanged (logged). Commit run: raises, so a broken input shows.
VNEXT_W = %(w)r
def _p7_vnext_bundles(root=Path('/kaggle/input')):
    found = {}
    for p in sorted(Path(root).rglob('vnext_model.pt')):
        d = p.parent
        if not ((d / 'config.json').is_file() and (d / 'model.py').is_file() and (d / 'features.py').is_file()):
            continue
        tag = d.name.lower()
        if 'vnext_a' in tag and 'a' not in found:
            found['a'] = d
        elif 'vnext_b' in tag and 'b' not in found:
            found['b'] = d
    return found


def _p7_blend(base_path, parts, out_path):
    import pandas as _pd
    E = _pd.read_parquet(base_path).set_index(['molecule_id', 'smiles'])
    score = (1.0 - sum(w for _, w in parts)) * _z_norm(E['neural_score'].astype(float).fillna(0.0))
    for p, w in parts:
        V = _pd.read_parquet(p).set_index(['molecule_id', 'smiles']).reindex(E.index)
        ok = V['neural_ok'].fillna(False).astype(bool)
        z = _z_norm(V['neural_score'].astype(float).where(ok)).fillna(0.0)
        score = score + w * z
    E['neural_score'] = score
    E.reset_index().to_parquet(out_path, index=False)


_P7_VNEXT = {'status': 'off'}
if VNEXT_W > 0:
    _p7_t0 = time.time()
    try:
        _vb = _p7_vnext_bundles()
        assert set(_vb) == {'a', 'b'}, f'vNext bundles not found: {sorted(_vb)}'
        _evid = ROOT / 'frozen_candidate_evidence.parquet'
        for _k, _d in sorted(_vb.items()):
            run_stage([sys.executable, CODE / 'neural_scores.py', _d, 'vnext_model.pt', _evid,
                       ROOT / 'effective_query_spectra.parquet', ROOT / f'neural_vnext_{_k}.parquet', 'cuda'],
                      ROOT / f'neural_vnext_{_k}.log', f'Neural scorer · final lists (vNext-{_k.upper()})', quiet=True)
        shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_0531_ensemble.parquet')
        _p7_blend(ROOT / 'neural_0531_ensemble.parquet',
                  [(ROOT / 'neural_vnext_a.parquet', VNEXT_W / 2), (ROOT / 'neural_vnext_b.parquet', VNEXT_W / 2)],
                  ROOT / 'neural_candidate_features.parquet')
        _P7_VNEXT = {'status': 'final_lists', 'bundles': {k: str(v) for k, v in _vb.items()}}
        if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():
            try:
                for _k, _d in sorted(_vb.items()):
                    run_stage([sys.executable, CODE / 'neural_scores.py', _d, 'vnext_model.pt', ROOT / 'outsider_evidence.parquet',
                               ROOT / 'effective_query_spectra.parquet', ROOT / f'outsider_vnext_{_k}.parquet', 'cuda'],
                              ROOT / f'outsiders_vnext_{_k}.log', f'Neural scorer · outside candidates (vNext-{_k.upper()})', quiet=True)
                shutil.copyfile(ROOT / 'outsider_neural_features.parquet', ROOT / 'outsider_0531_ensemble.parquet')
                _p7_blend(ROOT / 'outsider_0531_ensemble.parquet',
                          [(ROOT / 'outsider_vnext_a.parquet', VNEXT_W / 2), (ROOT / 'outsider_vnext_b.parquet', VNEXT_W / 2)],
                          ROOT / 'outsider_neural_features.parquet')
                _P7_VNEXT['status'] = 'final_lists+outsiders'
            except Exception as _e:
                if (ROOT / 'outsider_0531_ensemble.parquet').is_file():
                    shutil.copyfile(ROOT / 'outsider_0531_ensemble.parquet', ROOT / 'outsider_neural_features.parquet')
                if not IS_RERUN:
                    raise
                print(f'[vnext] outsider blend skipped ({type(_e).__name__}: {str(_e)[:200]})', flush=True)
    except Exception as _e:
        if (ROOT / 'neural_0531_ensemble.parquet').is_file():
            shutil.copyfile(ROOT / 'neural_0531_ensemble.parquet', ROOT / 'neural_candidate_features.parquet')
        _P7_VNEXT = {'status': 'failed', 'error': f'{type(_e).__name__}: {str(_e)[:300]}'}
        if not IS_RERUN:
            raise
    _P7_VNEXT['seconds'] = round(time.time() - _p7_t0, 1)
    print('[vnext]', _P7_VNEXT, flush=True)
    (ROOT / 'p7_vnext_audit.json').write_text(json.dumps(_P7_VNEXT, indent=2))

'''

STAGE3_MARK = '# ── Stage 3: Consensus & Candidate Selection'
NEURAL_MARK = '# ---- Dual-Neural Ensemble (0.480+ Base)'


def _unpack(src):
    m = re.search(r"b85decode\('([^']+)'\)", src)
    assert m and 'lzma' in src[:400]
    body = lzma.decompress(base64.b85decode(m.group(1))).decode()
    h = re.search(r"sha256\(_v66ag_body\)\.hexdigest\(\) == '([0-9a-f]+)'", src)
    assert h and hashlib.sha256(body.encode()).hexdigest() == h.group(1), 'packed cell hash mismatch'
    return body


def patch_vnext(nb, w=0.5):
    hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and 'lzma' in ''.join(c['source'])[:400]
            and NEURAL_MARK in _safe_unpack(''.join(c['source']))]
    assert len(hits) == 1, hits
    i = hits[0]
    body = _unpack(''.join(nb['cells'][i]['source']))
    assert body.count(STAGE3_MARK) == 1
    body = body.replace(STAGE3_MARK, (VNEXT_BLOCK % {'w': float(w)}) + STAGE3_MARK)
    body = ('# Upstream V66AG code cell 8 (dual-neural ensemble), UNPACKED by Phase 7 to add the vNext block below.\n'
            + body)
    compile(body, 'neural_cell', 'exec')
    nb['cells'][i]['source'] = body.splitlines(keepends=True)
    nb['cells'][i]['outputs'] = []
    return nb


def _safe_unpack(src):
    try:
        return _unpack(src)
    except Exception:
        return ''


def add_preflight(nb, sources):
    src = STRICT_PREFLIGHT % (list(sources),)
    compile(src, 'preflight', 'exec')
    first = next(j for j, c in enumerate(nb['cells']) if c['cell_type'] == 'code')
    nb['cells'].insert(first, dict(cell_type='code', id='p7-preflight', execution_count=None, metadata={}, outputs=[],
                                   source=src.splitlines(keepends=True)))
    return nb


def add_note(nb, text):
    nb['cells'].insert(0, dict(cell_type='markdown', id='p7-note', metadata={}, source=text.splitlines(keepends=True)))
    return nb


KAGGLE_META = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'phase7', 'kaggle_notebook_metadata_0531.json')


def embed_kaggle_metadata(nb, vnext_version_id=None):
    """Pin the 25 inputs (competition + 23 dataset versions + popwenman v80 kernel version) in the ipynb itself, so
    importing the notebook from GitHub attaches the exact inputs of the scored 0.531 run (no manual Add Input, no 404s)."""
    k = json.load(open(KAGGLE_META))
    if vnext_version_id:
        k['dataSources'].append({'sourceType': 'datasetVersion', 'sourceId': int(vnext_version_id)})
    nb['metadata']['kaggle'] = k
    return nb


def build(base, sources, arms=None, vnext_w=0.0, note='', vnext_version_id=None):
    nb = copy.deepcopy(base)
    nb = embed_kaggle_metadata(nb, vnext_version_id if vnext_w > 0 else None)
    if arms is not None:
        i = swap_index(nb)
        src = patch_swap(''.join(nb['cells'][i]['source']), arms)
        compile(src, 'swap', 'exec')
        nb['cells'][i]['source'] = src.splitlines(keepends=True)
        nb['cells'][i]['outputs'] = []
    if vnext_w > 0:
        nb = patch_vnext(nb, vnext_w)
    nb = add_preflight(nb, sources)
    if note:
        nb = add_note(nb, note)
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    return nb


NOTE = """## Phase 7 hand-off notebook: `{name}`
Base: the public **0.531** notebook (sanpier/casmi26-lb-0-531-neural-rank-1-swap), unchanged except: {change}

**Attach all {n} inputs listed in `REQUIRED_SOURCES` (the first code cell fails if any is missing).** A copy of the 0.531
notebook that lacked the jnliang V7/V9/V10/V11 scorers and the ICEBERG/GLACIER datasets scored 0.519, not 0.531.
"""

VARIANTS = [
    # name, slug, title, arms (None = scored swap cell verbatim), vnext weight, change text
    ('submission_1', 'casmi26-p7-sub1-0531-strict', 'CASMI26 P7 sub1 0531 strict inputs', None, 0.0,
     'pinned inputs in the notebook metadata + a strict pre-flight input check (no pipeline change; expected LB = 0.531).'),
    ('submission_2', 'casmi26-p7-sub2-swap-a15-b15', 'CASMI26 P7 sub2 swap a15 b15', {'a': 15, 'b': 15}, 0.0,
     'the neural rank-1 swap adds arm b (ICE-covered lists, 4 neural scorers + e160 fused margin agree, never on the STRAT '
     'weak group, cap 15) next to the scored arm a (cap 15).'),
    ('submission_3', 'casmi26-p7-sub3-swap-a30-b15', 'CASMI26 P7 sub3 swap a30 b15', {'a': 30, 'b': 15}, 0.0,
     'swap arm a cap 15 -> 30 and arm b cap 15 (completes the cap factorial with submission_1/2).'),
    ('submission_4', 'casmi26-p7-sub4-swap-a15-b30', 'CASMI26 P7 sub4 swap a15 b30', {'a': 15, 'b': 30}, 0.0,
     'arm a cap 15 (as scored) and arm b cap 30 (dose-response of arm b vs submission_2).'),
]
# vnext_w > 0 (own vNext-A/B scorers in the primary neural ensemble) is implemented and unit-tested but NOT shipped: it needs
# the trained weights as a Kaggle dataset input, which cannot be pinned from the API and the user can only submit notebooks.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--owner', required=True)
    ap.add_argument('--vnext-dataset', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--vnext-version-id', default=None, help='datasetVersion id of the uploaded vNext dataset (embedded for sub 3/4)')
    a = ap.parse_args()
    base = json.load(open(a.base))
    meta0 = json.load(open(a.meta))
    for name, slug, title, arms, w, change in VARIANTS:
        if a.only and name not in a.only:
            continue
        ds = list(meta0['dataset_sources']) + ([a.vnext_dataset] if w > 0 else [])
        sources = ds + meta0.get('kernel_sources', []) + meta0.get('competition_sources', [])
        nb = build(base, sources, arms, w, NOTE.format(name=name, change=change, n=len(sources)), a.vnext_version_id)
        d = os.path.join(a.out_dir, name)
        os.makedirs(d, exist_ok=True)
        fn = name + '.ipynb'
        txt = json.dumps(nb, indent=1, ensure_ascii=False)
        assert len(txt.encode()) < 1_000_000, f'{name}: {len(txt.encode())} B exceeds the 1 MB source limit'
        open(os.path.join(d, fn), 'w').write(txt)
        meta = {k: meta0[k] for k in ('language', 'kernel_type', 'enable_gpu', 'enable_tpu', 'enable_internet',
                                      'kernel_sources', 'competition_sources', 'model_sources', 'machine_shape') if k in meta0}
        meta.update(id=f'{a.owner}/{slug}', title=title, code_file=fn, is_private=True, keywords=[], dataset_sources=ds)
        json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
        print(f'{name}: arms={arms} vnext_w={w} sources={len(sources)} size={len(txt.encode())} B -> {d}/{fn}')


if __name__ == '__main__':
    main()
