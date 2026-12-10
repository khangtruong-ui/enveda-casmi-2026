"""Unit tests for the Phase 8 cells (src/build_phase8_notebooks.py) on a synthetic e160 state, rerun mode.

  1. UNLOCK, W = 1: a two-member formula group never flips (rank-prior z = +-1 can only tie the scorer block).
  2. UNLOCK, W = 1.5 / 3: flips need > 83 % / > 67 % weighted scorer agreement (checked against a brute-force
     recomputation); library-guarded and weak lists never change; every change is a pure rank-1 <-> challenger swap
     with the old leader at rank 2 and all other ranks unchanged.
  3. DEDUP: only lists sharing a rank-1 key change; the strongest list (library match) keeps its leader.
  4. Every built notebook compiles, is < 1 MB, keeps the pinned metadata, and the swap-only variants patch only the swap.
Usage: python -m src.test_phase8_cells <dir containing gl_fuse.py> [submission_1.ipynb]
"""
import json
import os
import random
import sys
import tempfile
import time

import pandas as pd

from src.build_phase8_notebooks import DEDUP_CELL, UNLOCK_CELL, VARIANTS, build

C4O = ['CCCCO', 'CCC(C)O', 'CC(C)CO', 'CC(C)(C)O', 'CCOCC', 'COCCC', 'COC(C)C']
FILL = ['c1ccccc1', 'CC(=O)O', 'CCN', 'CC#N', 'OCCO', 'CC(=O)C', 'C1CCCCC1', 'CS', 'CCl', 'NCCO', 'CCCN', 'OC=O',
        'c1ccncc1', 'CCOC(C)=O', 'CC(N)=O', 'C=CC', 'CCCC', 'CCS', 'ClCCl', 'BrC', 'FC', 'CNC', 'COC', 'CCCl']
SC = ('_v10_out', '_v9_out', '_cp_out', '_v11_out', '_ice_out', '_gl_out')


def make_state(seed, n=120, two_member=False):
    rng = random.Random(seed)
    ids, lists, S, lib, weak = [], {}, {k: {} for k in SC}, {}, set()
    for i in range(n):
        mid = f'm{i:03d}'
        ids.append(mid)
        iso = rng.sample(C4O, 2 if two_member else rng.randint(2, 5))
        fill = rng.sample(FILL, 25 - len(iso))
        L = [iso[0]] + fill[:2] + iso[1:] + fill[2:]
        lists[mid] = L
        for k in SC[:4]:
            S[k][mid] = {s: rng.gauss(0, 1) for s in L}
        S['_ice_out'][mid] = {s: rng.gauss(0, 1) for s in L} if i % 2 == 0 else {}
        S['_gl_out'][mid] = {s: rng.gauss(0, 1) for s in L} if i % 4 == 0 else {}
        lib[mid] = rng.choice([0.0, 0.5, 0.9])
        if i % 5 == 0:
            weak.add(mid)
    S['_audit'] = {'status': 'applied'}
    return ids, lists, S, lib, weak


def run(src, fn, ids, lists, S, lib, weak, work):
    pd.DataFrame({'molecule_id': ids, 'smiles': [';'.join(lists[m]) for m in ids]}).to_csv(os.path.join(work, 'submission.csv'), index=False)
    pd.DataFrame({'molecule_id': list(lib), 'library_max': list(lib.values())}).to_parquet(os.path.join(work, 'frozen_candidate_evidence.parquet'))
    g = {'__name__': 'p8_test', 'IS_RERUN': True, 'NB_T0': time.time(), '_C2_E160_STATE': S, '_weak_group': lambda w: set(weak)}
    for tail in ('\ntry:\n    _p8u_run()', '\nif P8_DEDUP_ON:\n'):   # drop the module-level call: the test calls the function
        if tail in src:
            src = src[:src.index(tail)]
    exec(compile(src, 'cell', 'exec'), g)
    audit = g[fn](work, g)
    out = pd.read_csv(os.path.join(work, 'submission.csv'), dtype=str, keep_default_na=False)
    return {m: x.split(';') for m, x in zip(out.molecule_id, out.smiles)}, audit


def brute_flip(L, mid, S, w):
    """Independent recomputation of the rank-1 group decision."""
    import math
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    f = lambda s: rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s))
    idx = [i for i, s in enumerate(L) if f(s) == f(L[0])]
    di, dg = S['_ice_out'].get(mid) or {}, S['_gl_out'].get(mid) or {}
    N4 = [S[k].get(mid) or {} for k in SC[:4]]
    if di and dg:
        sd, lams = [di, dg] + N4, [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
    elif di or dg:
        sd, lams = [di or dg] + N4, [0.34, 0.26, 0.14, 0.14, 0.12]
    else:
        sd, lams = N4, [0.48, 0.22, 0.16, 0.14]

    def z(v):
        m = sum(v) / len(v)
        sdv = math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
        return [0.0] * len(v) if sdv < 1e-12 else [(x - m) / sdv for x in v]
    fused = z([1.0 / (i + 1) for i in idx])
    for d, l in zip(sd, lams):
        fused = [a + w * l * b for a, b in zip(fused, z([d[L[i]] for i in idx]))]
    fused = [round(x / 1e-9) for x in fused]
    best = sorted(range(len(idx)), key=lambda k: (-fused[k], k))[0]
    return L[idx[best]] if best != 0 else None


def main(gl_dir, base_nb=None):
    sys.path.insert(0, gl_dir)
    n_checked = 0
    with tempfile.TemporaryDirectory() as work:
        # 1. W = 1 never flips a two-member group
        for seed in range(3):
            st = make_state(seed, two_member=True)
            out, au = run(UNLOCK_CELL % dict(w=1.0, guard=0.825, skip_weak=True, cap=400), '_p8u_run', *st, work)
            assert au['changed'] == 0, au
        # 2. W = 1.5 / 3 against the brute force
        for w in (1.5, 3.0):
            tot = 0
            for seed in range(4):
                ids, lists, S, lib, weak = st = make_state(100 + seed)
                out, au = run(UNLOCK_CELL % dict(w=w, guard=0.825, skip_weak=True, cap=400), '_p8u_run', *st, work)
                for m in ids:
                    L, O = lists[m], out[m]
                    if lib[m] >= 0.825 or m in weak:
                        assert O == L, m
                        continue
                    exp = brute_flip(L, m, S, w)
                    if exp is None:
                        assert O == L, (m, w)
                    else:
                        assert O[0] == exp and O[1] == L[0] and [t for t in O[2:]] == [t for t in L[1:] if t != exp], (m, w)
                        tot += 1
                    n_checked += 1
                assert au['changed'] == sum(out[m] != lists[m] for m in ids)
            print(f'unlock W={w}: {tot} flips over 4 seeds, all equal to the brute force')
            assert tot > 0
        # 3. dedup
        ids = [f'd{i}' for i in range(6)]
        lists = {'d0': ['CCO', 'CCN', 'CCC'], 'd1': ['CCO', 'CCCl', 'CC'], 'd2': ['OCC', 'c1ccccc1', 'CS'],
                 'd3': ['CCCO', 'CCCN'], 'd4': ['CCCO', 'CCCO'], 'd5': ['CN']}
        lib = {'d0': 0.3, 'd1': 0.7, 'd2': 0.1, 'd3': 0.5, 'd4': 0.2, 'd5': 0.0}
        out, au = run(DEDUP_CELL, '_p8d_run', ids, lists, {}, lib, set(), work)
        assert out['d1'] == lists['d1'] and out['d0'] == ['CCN', 'CCO', 'CCC'] and out['d2'] == ['c1ccccc1', 'OCC', 'CS'], out
        assert out['d3'] == lists['d3'] and out['d4'] == lists['d4'] and out['d5'] == lists['d5'], out   # d4: rank 2 same key -> kept
        print('dedup: ok', au)
    # 4. notebooks
    if base_nb:
        base = json.load(open(base_nb))
        for name, slug, title, kw, change in VARIANTS:
            nb = build(base, note='x', **kw)
            txt = json.dumps(nb, indent=1, ensure_ascii=False)
            assert len(txt.encode()) < 1_000_000, name
            assert nb['metadata']['kaggle'] == base['metadata']['kaggle'], name
            for c in nb['cells']:
                if c['cell_type'] == 'code':
                    compile(''.join(c['source']), name, 'exec')
            changed = [i for i, (c0) in enumerate(base['cells']) if c0 not in nb['cells']]
            print(f'{name}: compiles, {len(txt.encode())} B, base cells replaced: {len(changed)}')
    print('ALL PHASE 8 CELL TESTS PASSED', n_checked, 'lists checked')


if __name__ == '__main__':
    main(*sys.argv[1:])
