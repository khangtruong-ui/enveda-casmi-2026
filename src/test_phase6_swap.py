"""Equivalence + behaviour tests for the Phase 6 swap patch (src/build_phase6_variants.py).

Runs the scored 0.531 swap cell and the patched cell on the same synthetic e160 state in rerun mode:
  1. C2_ARMS={'a': 15} must write a byte-identical submission.csv to the original cell.
  2. Multi-arm variants: arm-a fires nest (cap 15 subset of cap 30), arm b never fires on the weak group,
     arms are disjoint, and every changed row is a pure leader/challenger swap.
Usage: python -m src.test_phase6_swap <original_swap_cell.py>
"""
import os
import random
import sys
import tempfile
import time

import pandas as pd

from src.build_phase6_variants import patch_swap

C4O = ['CCCCO', 'CCC(C)O', 'CC(C)CO', 'CC(C)(C)O', 'CCOCC', 'COCCC', 'COC(C)C']          # C4H10O
C5O = ['CCCCCO', 'CCCC(C)O', 'CCC(C)CO', 'CC(C)CCO', 'CCOCCC', 'COCCCC', 'CCC(O)CC']      # C5H12O
FILL = ['c1ccccc1', 'CC(=O)O', 'CCN', 'CC#N', 'OCCO', 'CC(=O)C', 'C1CCCCC1', 'CS', 'CCl', 'NCCO', 'CCCN', 'OC=O',
        'c1ccncc1', 'CCOC(C)=O', 'CC(N)=O', 'C=CC', 'CCCC', 'CCS', 'ClCCl', 'BrC', 'FC', 'CNC', 'COC', 'CCCl']


def make_state(seed=0, n=80):
    rng = random.Random(seed)
    ids, lists, S = [], {}, {k: {} for k in ('_v10_out', '_v9_out', '_cp_out', '_v11_out', '_ice_out', '_gl_out')}
    lib, weak = {}, set()
    for i in range(n):
        mid = f'm{i:03d}'
        ids.append(mid)
        iso = rng.choice([C4O, C5O])[:]
        rng.shuffle(iso)
        fill = rng.sample(FILL, 25 - len(iso))
        L = [iso[0]] + fill[:3] + iso[1:] + fill[3:]
        lists[mid] = L
        covered = i % 2 == 0
        for k in ('_v10_out', '_v9_out', '_cp_out', '_v11_out'):
            S[k][mid] = {s: rng.gauss(0, 1) for s in L}
        S['_ice_out'][mid] = {s: rng.gauss(0, 1) for s in L} if covered else {}
        S['_gl_out'][mid] = {s: rng.gauss(0, 1) for s in L} if covered and i % 4 == 0 else {}
        lib[mid] = rng.choice([0.0, 0.5, 0.9])
        if covered and i % 3 == 0:
            weak.add(mid)
    S['_audit'] = {'status': 'applied'}
    return ids, lists, S, lib, weak


def run_cell(src, ids, lists, S, lib, weak, work):
    pd.DataFrame({'molecule_id': ids, 'smiles': [';'.join(lists[m]) for m in ids]}).to_csv(os.path.join(work, 'submission.csv'), index=False)
    pd.DataFrame({'molecule_id': list(lib), 'library_max': list(lib.values())}).to_parquet(os.path.join(work, 'frozen_candidate_evidence.parquet'))
    g = {'__name__': 'c2_test', 'IS_RERUN': True, 'NB_T0': time.time(), '_C2_E160_STATE': S, '_weak_group': lambda w: set(weak)}
    exec(compile(src, 'swap', 'exec'), g)
    audit = g['_c2_run'](work, g)
    return open(os.path.join(work, 'submission.csv')).read(), audit


def main(orig_path):
    orig = open(orig_path).read()
    for seed in range(5):
        st = make_state(seed, n=int(os.environ.get("N_MOL", 80)))
        with tempfile.TemporaryDirectory() as w1, tempfile.TemporaryDirectory() as w2:
            o, ao = run_cell(orig, *st, w1)
            p, ap = run_cell(patch_swap(orig, {'a': 15}), *st, w2)
        assert o == p, f'seed {seed}: a15 patch differs from the scored cell'
        assert [e['mid'] for e in ao['fired']] == [e['mid'] for e in ap['fired']]
        res = {}
        for arms in ({'a': 15}, {'a': 30}, {'a': 15, 'b': 15}, {'a': 30, 'b': 15}):
            with tempfile.TemporaryDirectory() as w:
                txt, au = run_cell(patch_swap(orig, arms), *st, w)
            fired = au['fired']
            mids = [e['mid'] for e in fired]
            assert len(set(mids)) == len(mids)
            assert sum(e['branch'] == 'blind' for e in fired) <= arms['a']
            assert sum(e['branch'] != 'blind' for e in fired) <= arms.get('b', 0)
            assert not any(e['mid'] in st[4] for e in fired if e['branch'] != 'blind'), 'arm b fired on the weak group'
            new = dict(pd.read_csv(pd.io.common.StringIO(txt)).values)
            for e in fired:
                L = new[e['mid']].split(';')
                assert L[0] == e['chal'] and L[1] == e['lead'] and sorted(L) == sorted(st[1][e['mid']])
            res[tuple(sorted(arms.items()))] = au
        a15 = {e['mid'] for e in res[(('a', 15),)]['fired']}
        a30 = {e['mid'] for e in res[(('a', 30),)]['fired']}
        assert a15 <= a30
        print(f'seed {seed}: ok | a15 fires {len(a15)}, a30 fires {len(a30)}, '
              f"a15b15 fires {res[(('a', 15), ('b', 15))]['written']} (b weak_skipped "
              f"{res[(('a', 15), ('b', 15))]['stats']['b'].get('weak_skipped')}), a30b15 fires {res[(('a', 30), ('b', 15))]['written']}")
    print('ALL PHASE 6 SWAP TESTS PASSED')


if __name__ == '__main__':
    main(sys.argv[1])
