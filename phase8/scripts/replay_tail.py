"""Replay the tail cells (weak helper -> end) of Phase 8 notebooks in-process on a finished local pipeline state,
without Jupyter or a pipeline re-run. Needs: /kaggle/working left by phase8/scripts/run_variants_local.py, its
submission_post_e160.csv, and the pickled e160 state (/workspace/p8_e160_state.pkl).

Mode 'weakdiag' (diagnostic only) opens every guard so the STRAT code paths run on the library-matched visible
molecules: library guards -> None, weak-group lib_tau -> 9.9, and the weak group's "external library left rank 1
alone" condition forced True. The weak group then = all lists (positive-only) or all lists in any mode (P8_WEAK_ALL_MODES).

Usage: python phase8/scripts/replay_tail.py --snap /workspace/p8run/submission_post_e160.csv --out /workspace/p8replay \
           submission/submission_1.ipynb submission/submission_9.ipynb ...
"""
import argparse
import glob
import hashlib
import io
import json
import os
import pickle
import re
import shutil
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

WORK = Path('/kaggle/working')
COMP = Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra')
WEAK_MARK = '# ===== Ours: the weak group (helper) ====='
TAIL_FILES = ('c2*', 'p8_*', 'submission_pre_strat.csv', 'submission_pre_p8unlock.csv', 'submission_pre_c2probe.csv',
              'submission_pre_p8dedup.csv', '000-v66ag-proof.json', 'submission.csv.*')


def tail_sources(nb_path):
    nb = json.load(open(nb_path))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    i = [k for k, s in enumerate(cells) if s.startswith(WEAK_MARK)]
    assert len(i) == 1
    return cells[i[0]:]


def weakdiag(src):
    src = src.replace("def _weak_group(work='/kaggle/working', lib_tau=0.825):", "def _weak_group(work='/kaggle/working', lib_tau=9.9):")
    src = src.replace('r1(pr.get(m, x0)) == r1(cur.get(m, x0))', 'True')
    src = re.sub(r'^P8_UNLOCK_LIB_GUARD = [^\n]*', 'P8_UNLOCK_LIB_GUARD = None', src, flags=re.M)
    src = re.sub(r'^C2_LIB_GUARD = [^\n#]*', 'C2_LIB_GUARD = None  ', src, flags=re.M)
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snap', required=True)
    ap.add_argument('--state', default='/workspace/p8_e160_state.pkl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--modes', nargs='+', default=['weakdiag'])
    ap.add_argument('--subset', help='subset_ids.json of the run (the visible test/sample are cut to it, then restored)')
    ap.add_argument('nbs', nargs='+')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gl = sorted(glob.glob('/kaggle/input/**/gl_fuse.py', recursive=True), key=len)[0]
    sys.path.insert(0, os.path.dirname(gl))
    S = pickle.load(open(a.state, 'rb'))
    backup = Path('/kaggle/_orig_comp')
    if a.subset:
        ids = set(json.load(open(a.subset)))
        t = pd.read_parquet(backup / 'test.parquet'); smp = pd.read_csv(backup / 'sample_submission.csv', dtype=str)
        t[t.molecule_id.astype(str).isin(ids)].to_parquet(COMP / 'test.parquet', index=False)
        smp[smp.molecule_id.isin(ids)].to_csv(COMP / 'sample_submission.csv', index=False)
    try:
        run_all(a, out, S)
    finally:
        if a.subset:
            for f in ('test.parquet', 'sample_submission.csv'):
                shutil.copy2(backup / f, COMP / f)


def run_all(a, out, S):
    summary = {}
    for nbp in a.nbs:
        name = Path(nbp).stem
        for mode in a.modes:
            for pat in TAIL_FILES:
                for f in WORK.glob(pat):
                    f.unlink()
            shutil.copy2(a.snap, WORK / 'submission.csv')
            g = {'__name__': '__main__', 'IS_RERUN': mode != 'strict', 'NB_T0': time.time(), 'COMP': COMP,
                 '_C2_E160_STATE': S, '_v66ag_hash': hashlib}
            buf, err = io.StringIO(), None
            try:
                with redirect_stdout(buf):
                    for src in tail_sources(nbp):
                        exec(compile(weakdiag(src) if mode == 'weakdiag' else src, name, 'exec'), g)
            except Exception as e:
                err = repr(e)[:2000]
            txt = buf.getvalue()
            d = out / name / mode; d.mkdir(parents=True, exist_ok=True)
            (d / 'stdout.txt').write_text(txt + ('\n' + err if err else ''))
            shutil.copy2(WORK / 'submission.csv', d / 'submission.csv')
            lines = [l[:400] for l in txt.splitlines() if l.startswith(('[strat]', '[p8-', '[c2'))]
            summary[f'{name}/{mode}'] = dict(err=err, fail=[m for m in ('failed in the scoring rerun', 'Traceback', 'unexpected error') if m in txt],
                                             lines=lines)
            print(name, mode, 'ERR' if err else 'ok', summary[f'{name}/{mode}']['fail'])
            for l in lines:
                print('   ', l[:300])
    ctrl = {}
    for mode in a.modes:
        p = out / 'submission_1' / mode / 'submission.csv'
        if p.exists():
            d = pd.read_csv(p, dtype=str, keep_default_na=False)
            ctrl[mode] = dict(zip(d.molecule_id, d.smiles))
    for k in summary:
        name, mode = k.split('/')
        if mode in ctrl:
            d = pd.read_csv(out / name / mode / 'submission.csv', dtype=str, keep_default_na=False)
            summary[k]['rank1_vs_ctrl'] = int(sum(x.split(';')[0] != ctrl[mode][m].split(';')[0] for m, x in zip(d.molecule_id, d.smiles)))
            summary[k]['changed_vs_ctrl'] = int(sum(x != ctrl[mode][m] for m, x in zip(d.molecule_id, d.smiles)))
            print(k, 'vs control: changed', summary[k]['changed_vs_ctrl'], 'rank1', summary[k]['rank1_vs_ctrl'])
    json.dump(summary, open(out / 'replay_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
