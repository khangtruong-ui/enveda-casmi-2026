"""Unit tests for the Phase 9 cells (src/build_phase9_notebooks.py) on synthetic e160 states, rerun mode.

  1. The generalised UNLOCK cell with the Phase 9 knobs off is output-identical to the shipped Phase 8 cell
     (submission_6, LB 0.535) at W = 1.5 / 3 / 6 / 1000, over many random states.
  2. FULL: rank 1 changes exactly where the swap mode changes it (same challenger, old leader at rank 2), every list is
     a permutation of its old top 25 that only moves candidates inside their same-formula slots, guarded / weak lists
     never change.
  3. XFORM: only pure rank-1 <-> challenger swaps, and a superset of the lists eligible for a flip is scanned.
  4. only=: lists outside the set never change (the weak-group pass after STRAT).
  5. NEON17 patch: the decompressed body matches the upstream cell plus the listed patches; the rank-1 unlocked order
     puts the best-scored candidate first and the old leader second, and keeps every other relative order.
  6. Every built notebook compiles, is < 1 MB, keeps the submission_6 cells it does not change, pins the neon input
     (ipynb metadata, kernel metadata, pre-flight) exactly when it uses NEON17.
Usage: python -m src.test_phase9_cells <dir containing gl_fuse.py> submission/submission_6.ipynb phase9/upstream/neon17_cell_0532.py
"""
import base64
import json
import lzma
import os
import re
import sys
import tempfile

import numpy as np

from src.build_phase8_notebooks import UNLOCK_CELL, UNLOCK_MARK, _find
from src.build_phase9_notebooks import (NEON_DATASET, NEON_MARK, NEON_PATCHES, NEON_VERSION_ID, UNLOCK9_CELL, VARIANTS,
                                        build, neon_cell)
from src.test_phase8_cells import make_state, run


def u9(**k):
    d = dict(w=3.0, guard=0.825, skip_weak=True, cap=400, full=False, xform=False, weak_post=False)
    d.update(k)
    return UNLOCK9_CELL % d


def formula(s):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s))


def run_only(src, only, st, work):
    """run() with _p8u_run(only=...)"""
    import time
    import pandas as pd
    ids, lists, S, lib, weak = st
    pd.DataFrame({'molecule_id': ids, 'smiles': [';'.join(lists[m]) for m in ids]}).to_csv(os.path.join(work, 'submission.csv'), index=False)
    pd.DataFrame({'molecule_id': list(lib), 'library_max': list(lib.values())}).to_parquet(os.path.join(work, 'frozen_candidate_evidence.parquet'))
    g = {'__name__': 'p9_test', 'IS_RERUN': True, 'NB_T0': time.time(), '_C2_E160_STATE': S, '_weak_group': lambda w: set(weak)}
    src = src[:src.index('\ntry:\n    _p8u_run()')]
    exec(compile(src, 'cell', 'exec'), g)
    au = g['_p8u_run'](work, g, only=only, tag='p9_unlock_weak')
    out = pd.read_csv(os.path.join(work, 'submission.csv'), dtype=str, keep_default_na=False)
    return {m: x.split(';') for m, x in zip(out.molecule_id, out.smiles)}, au


def test_cells(work):
    n = 0
    # 1. equivalence with the shipped Phase 8 cell
    for w in (1.5, 3.0, 6.0, 1000.0):
        for seed in range(6):
            st = make_state(300 + seed, two_member=seed % 2 == 0)
            o8, a8 = run(UNLOCK_CELL % dict(w=w, guard=0.825, skip_weak=True, cap=400), '_p8u_run', *st, work)
            o9, a9 = run(u9(w=w), '_p8u_run', *st, work)
            assert o8 == o9, (w, seed)
            assert a8['changed'] == a9['changed'] and a8['stats'] == {k: v for k, v in a9['stats'].items()}, (a8, a9)
            n += len(o8)
    print(f'[1] P9 cell (knobs off) == P8 cell on {n} lists')
    # 2. FULL
    tot_r1 = tot_re = 0
    for w in (3.0, 6.0):
        for seed in range(4):
            ids, lists, S, lib, weak = st = make_state(400 + seed)
            osw, _ = run(u9(w=w), '_p8u_run', *st, work)
            ofu, au = run(u9(w=w, full=True), '_p8u_run', *st, work)
            for m in ids:
                L, A, B = lists[m], osw[m], ofu[m]
                assert sorted(B) == sorted(L) and B[25:] == L[25:], m
                if lib[m] >= 0.825 or m in weak:
                    assert B == L, m
                    continue
                assert A[0] == B[0], (m, A[:3], B[:3])                  # same rank-1 decision as the swap mode
                if B[0] != L[0]:
                    assert B[1] == L[0], m                               # hedge
                    tot_r1 += 1
                else:                                                    # leader kept: every candidate stays in its formula's slots
                    fl, fb = [formula(s) for s in L[:25]], [formula(s) for s in B[:25]]
                    assert fl == fb, m
                tot_re += B != L
            assert au['changed'] == sum(ofu[m] != lists[m] for m in ids) and au['rank1_changed'] == sum(ofu[m][0] != lists[m][0] for m in ids)
    print(f'[2] FULL: {tot_r1} rank-1 flips (identical to the swap mode), {tot_re} lists reordered')
    assert tot_r1 > 0 and tot_re > tot_r1
    # 3. XFORM
    fl = 0
    for seed in range(4):
        ids, lists, S, lib, weak = st = make_state(500 + seed)
        ox, au = run(u9(xform=True), '_p8u_run', *st, work)
        for m in ids:
            L, O = lists[m], ox[m]
            if O != L:
                assert O[1] == L[0] and O[2:] == [t for t in L[1:] if t != O[0]], m
                assert lib[m] < 0.825 and m not in weak
                fl += 1
    print(f'[3] XFORM: {fl} pure rank-1 swaps')
    assert fl > 0
    # 4. only=
    ids, lists, S, lib, weak = st = make_state(600)
    only = set(ids[::3])
    oo, au = run_only(u9(), only, st, work)
    ch = [m for m in ids if oo[m] != lists[m]]
    assert ch and set(ch) <= only, ch
    assert all(lib[m] < 0.825 for m in ch)
    print(f'[4] only=: {len(ch)} changes, all inside the set (weak lists included: {sum(m in weak for m in ch)})')


def test_neon(neon_src):
    for keep1 in (True, False):
        cell = neon_cell(neon_src, w_log=0.62, keep1=keep1)
        blob = re.search(r"b85decode\('([^']+)'\)", cell).group(1)
        body = lzma.decompress(base64.b85decode(blob)).decode()
        exp = neon_src
        for old, new in NEON_PATCHES:
            exp = exp.replace(old, new % dict(w_log=0.62, keep1=keep1) if '%(' in new else new)
        assert body == exp
        assert f'P9_NEON_KEEP1 = {keep1!r}' in body and 'NEON17_W_LOG = 0.62' in body
    # the unlocked order logic (same lines as the patch)
    rng = np.random.default_rng(0)
    flips = 0
    for _ in range(2000):
        K = int(rng.integers(3, 26))
        sc = -np.log1p(np.arange(K)) + 0.62 * rng.normal(size=K) * 2
        order = np.argsort(-sc, kind="stable")
        if int(order[0]) != 0:
            order = np.concatenate([[order[0], 0], [i for i in order[1:] if int(i) != 0]])
            flips += 1
            assert int(order[0]) == int(np.argmax(sc)) and int(order[1]) == 0
        assert sorted(int(i) for i in order) == list(range(K))
        rest = [int(i) for i in order if int(i) not in (0, int(order[0]))]
        assert rest == [int(i) for i in np.argsort(-sc, kind='stable') if int(i) not in (0, int(order[0]))]
    print(f'[5] NEON17 patch ok; unlocked order: {flips}/2000 synthetic flips, hedge + order checks pass')


def test_notebooks(base_nb, neon_src):
    base = json.load(open(base_nb))
    bk = base['metadata']['kaggle']
    for name, slug, title, kw, change in VARIANTS:
        nb = build(base, neon_src, note='x', **kw)
        txt = json.dumps(nb, indent=1, ensure_ascii=False)
        assert len(txt.encode()) < 1_000_000, name
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                compile(''.join(c['source']), name, 'exec')
        ids = [d['sourceId'] for d in nb['metadata']['kaggle']['dataSources']]
        pf = ''.join(nb['cells'][_find(nb, '# ── Phase 7 pre-flight (STRICT)')]['source'])
        has_neon = any(''.join(c['source']).startswith(NEON_MARK) for c in nb['cells'] if c['cell_type'] == 'code')
        assert has_neon == bool(kw.get('neon')), name
        assert (NEON_VERSION_ID in ids) == has_neon and (NEON_DATASET in pf) == has_neon, name
        assert [d for d in nb['metadata']['kaggle']['dataSources'] if d['sourceId'] != NEON_VERSION_ID] == bk['dataSources'], name
        assert {k: v for k, v in nb['metadata']['kaggle'].items() if k != 'dataSources'} == {k: v for k, v in bk.items() if k != 'dataSources'}
        try:
            _find(nb, UNLOCK_MARK)
            raise AssertionError('P8 unlock cell left in ' + name)
        except AssertionError as e:
            if 'left in' in str(e):
                raise
        base_code = [''.join(c['source']) for c in base['cells'] if c['cell_type'] == 'code']
        new_code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        gone = [s.split('\n')[0][:60] for s in base_code if s not in new_code]
        print(f'{name}: compiles, {len(txt.encode())} B, neon={has_neon}, base code cells changed: {gone}')


def main(gl_dir, base_nb, neon_path):
    sys.path.insert(0, gl_dir)
    neon_src = open(neon_path).read()
    with tempfile.TemporaryDirectory() as work:
        test_cells(work)
    test_neon(neon_src)
    test_notebooks(base_nb, neon_src)
    print('ALL PHASE 9 CELL TESTS PASSED')


if __name__ == '__main__':
    main(*sys.argv[1:])
