"""Run a Kaggle submission notebook locally under a /kaggle mirror (no Kaggle kernel needed).

Kaggle's indefinite-queue outage (see .agents/skills/kaggle-queue-outage) makes every Kaggle run a
12 h+ wait, so arms are checked here instead. The steps:
  1. Optionally swap the visible test for a random N-molecule subset. A different spectrum signature
     makes the notebook take the scoring-rerun path (IS_RERUN), which is the path Kaggle scores.
  2. Execute the notebook cell by cell in ONE Jupyter kernel, up to and including the STRAT cell.
  3. Replay the neural rank-1 swap cell (C2_ARMS) once per arm in the same kernel. The cell reads
     the e160 member scores from kernel globals, so the pipeline runs once and every arm sees the
     same pre-swap state. Before each arm, submission.csv is restored from the pre-swap snapshot.
     Outputs go to <out>/arm_<name>/.
  4. Restore the original competition files.

Usage (inputs mirrored by phase6/scripts/fetch_kaggle_inputs.sh):
  python phase6/scripts/run_local.py --nb submission.ipynb --n-mol 80 --out /path/out \
      --arms "a15={'a': 15}" "a30={'a': 30}" "a15b15={'a': 15, 'b': 15}" "a30b15={'a': 30, 'b': 15}"
"""
import argparse
import json
import os
import re
import shutil

import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

COMP = Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra')
BACKUP = Path('/kaggle/_orig_comp')
WORK = Path('/kaggle/working')
SWAP_MARK = '# ===== ours (7 Dec, real attempt from council branch C2'


def make_subset(n, seed, exclude=()):
    import numpy as np
    import pandas as pd
    BACKUP.mkdir(parents=True, exist_ok=True)
    for f in ('test.parquet', 'sample_submission.csv'):
        if not (BACKUP / f).exists():
            shutil.copy2(COMP / f, BACKUP / f)
    test = pd.read_parquet(BACKUP / 'test.parquet')
    sample = pd.read_csv(BACKUP / 'sample_submission.csv', dtype=str)
    pool = [m for m in sample.molecule_id.values if m not in set(exclude)]
    ids = np.random.default_rng(seed).choice(pool, size=n, replace=False)
    keep = set(ids)
    test[test.molecule_id.astype(str).isin(keep)].to_parquet(COMP / 'test.parquet', index=False)
    sample[sample.molecule_id.isin(keep)].to_csv(COMP / 'sample_submission.csv', index=False)
    return sorted(keep)


def restore():
    for f in ('test.parquet', 'sample_submission.csv'):
        if (BACKUP / f).exists():
            shutil.copy2(BACKUP / f, COMP / f)


def swap_source(nb):
    """Source of the swap cell (stored unpacked in the notebook)."""
    for i, c in enumerate(nb.cells):
        if c.cell_type != 'code':
            continue
        src = ''.join(c.source)
        if src.lstrip().startswith(SWAP_MARK):
            return i, src
    raise SystemExit('swap cell not found')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nb', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-mol', type=int, default=0, help='0 = keep the visible test (commit smoke path)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exclude', default='', help='subset_ids.json of an earlier run: draw disjoint molecules')
    ap.add_argument('--rerun-env', action='store_true', help='set KAGGLE_IS_COMPETITION_RERUN=1')
    ap.add_argument('--arms', nargs='*', default=[],
                    help="name={'a': 15} or name={'a': 15}|C2_LIB_GUARD=None (|-separated top-level overrides; diagnostics only)")
    ap.add_argument('--cell-timeout', type=int, default=6 * 3600)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(a.nb, as_version=4)
    i_swap, swap_src = swap_source(nb)
    log = open(out / 'run_log.jsonl', 'a')

    def rec(**k):
        k['t'] = round(time.time(), 1); log.write(json.dumps(k) + '\n'); log.flush(); print(k, flush=True)

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    ids = make_subset(a.n_mol, a.seed, json.load(open(a.exclude)) if a.exclude else ()) if a.n_mol else None
    if ids:
        (out / 'subset_ids.json').write_text(json.dumps(ids))
    if a.rerun_env:
        os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    rec(event='start', nb=a.nb, n_mol=a.n_mol, seed=a.seed, swap_cell=i_swap)
    client = NotebookClient(nb, timeout=a.cell_timeout, kernel_name='python3', allow_errors=False,
                            resources={'metadata': {'path': str(WORK)}})
    try:
        with client.setup_kernel():
            for i, cell in enumerate(nb.cells):
                if i >= i_swap:
                    break
                if cell.cell_type != 'code':
                    continue
                t0 = time.time()
                try:
                    client.execute_cell(cell, i)
                    rec(event='cell', i=i, s=round(time.time() - t0, 1), ok=True)
                except Exception as e:  # keep going: Kaggle would also stop here, so record and stop
                    rec(event='cell', i=i, s=round(time.time() - t0, 1), ok=False, err=repr(e)[:2000])
                    raise
                finally:
                    nbformat.write(nb, out / 'executed_partial.ipynb')
            pre = out / 'submission_pre_swap.csv'
            shutil.copy2(WORK / 'submission.csv', pre)
            # Cells after the swap (e.g. the proof cell) are run for each arm too.
            tail = [c for c in nb.cells[i_swap + 1:] if c.cell_type == 'code']
            for spec in a.arms:
                name, rest = spec.split('=', 1)
                arms, *overrides = rest.split('|')
                shutil.copy2(pre, WORK / 'submission.csv')
                for f in WORK.glob('c2*'):
                    f.unlink()
                src = re.sub(r"^C2_ARMS = \{[^}]*\}", f"C2_ARMS = {arms}", swap_src, count=1, flags=re.M)
                cur = re.search(r"^C2_ARMS = (\{[^}]*\})", swap_src, flags=re.M)
                assert src != swap_src or (cur and cur.group(1).replace(' ', '') == arms.replace(' ', '')), 'C2_ARMS line not found'
                for ov in overrides:                       # e.g. C2_LIB_GUARD=None (diagnostic: open the library guard)
                    var = ov.split('=', 1)[0].strip()
                    src, n = re.subn(rf"^{var} = [^\n#]*", ov.strip() + '  ', src, count=1, flags=re.M)
                    assert n == 1, f'override target {var} not found'
                cell = nbformat.v4.new_code_cell(src)
                t0 = time.time()
                client.execute_cell(cell, i_swap)
                for tc in tail:
                    client.execute_cell(nbformat.v4.new_code_cell(tc.source), i_swap + 1)
                d = out / f'arm_{name}'; d.mkdir(exist_ok=True)
                shutil.copy2(WORK / 'submission.csv', d / 'submission.csv')
                for f in WORK.glob('c2*'):
                    shutil.copy2(f, d / f.name)
                (d / 'stdout.txt').write_text(''.join(o.get('text', '') for o in cell.outputs if o.get('output_type') == 'stream'))
                rec(event='arm', name=name, arms=rest, s=round(time.time() - t0, 1))
    finally:
        nbformat.write(nb, out / 'executed_partial.ipynb')
        restore()
        rec(event='end')


if __name__ == '__main__':
    main()
