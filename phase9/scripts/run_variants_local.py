"""Phase 9 local check (copy of phase8/scripts/run_variants_local.py; open mode also opens NEON17's library shield,
and the NEON17 / Phase 9 audit files are kept). Phase 8 local check: run the 0.531 pipeline ONCE through the six-model e160 fusion, then replay the tail cells of
every variant notebook from that same state (all Phase 8 changes sit after e160).

Per variant three passes, each starting from the same post-e160 submission.csv:
  shipped  the variant's tail cells as written (scoring-rerun path, IS_RERUN True).
  open     diagnostic: library guards opened (P8_UNLOCK_LIB_GUARD / C2_LIB_GUARD -> None, weak-group lib_tau -> 9.9). The
           visible molecules are all library-matched, so guarded code paths (and STRAT) never fire on them; opening the
           guards exercises the write paths.
  strict   commit path (IS_RERUN False): every Phase 8 cell and the swap raise on a code error instead of failing closed.
The tail cells' stdout is scanned for fail-closed markers ('failed in the scoring rerun', 'Traceback', 'error:').

Usage (inputs mirrored under /kaggle/input):
  python phase8/scripts/run_variants_local.py --base submission/submission_1.ipynb --variants submission/submission_{1,5,6,...}.ipynb \
      --n-mol 80 --seed 21 --out /workspace/p8run
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'phase6' / 'scripts'))
from run_local import WORK, make_subset, restore  # noqa: E402

WEAK_MARK = '# ===== Ours: the weak group (helper) ====='
FAIL_MARKERS = ('failed in the scoring rerun', 'failed in scoring rerun', 'Traceback', 'unexpected error', "'error: ", 'WARN: model', 'failed (')


def tail_cells(nb):
    idx = [i for i, c in enumerate(nb.cells) if c.cell_type == 'code' and ''.join(c.source).startswith(WEAK_MARK)]
    assert len(idx) == 1, idx
    return idx[0], [c for c in nb.cells[idx[0]:] if c.cell_type == 'code']


def open_guards(src):
    src = src.replace("def _weak_group(work='/kaggle/working', lib_tau=0.825):", "def _weak_group(work='/kaggle/working', lib_tau=9.9):")
    src = re.sub(r'^P8_UNLOCK_LIB_GUARD = [^\n]*', 'P8_UNLOCK_LIB_GUARD = None', src, flags=re.M)
    src = re.sub(r'^C2_LIB_GUARD = [^\n#]*', 'C2_LIB_GUARD = None  ', src, flags=re.M)
    if src.startswith('# ===== ours (Phase 9): cosmorin 0.532'):        # the NEON17 cell is stored lzma+b85: open it up
        import base64, lzma
        blob = re.search(r"b85decode\('([^']+)'\)", src).group(1)
        src = lzma.decompress(base64.b85decode(blob)).decode()
        assert src.count('NEON17_LIB_SHIELD_TAU = 0.80') == 1
        src = src.replace('NEON17_LIB_SHIELD_TAU = 0.80', 'NEON17_LIB_SHIELD_TAU = 9.9')
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--variants', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-mol', type=int, default=80)
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--cell-timeout', type=int, default=6 * 3600)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / 'run_log.jsonl', 'a')

    def rec(**k):
        k['t'] = round(time.time(), 1); log.write(json.dumps(k) + '\n'); log.flush(); print(k, flush=True)

    base = nbformat.read(a.base, as_version=4)
    i_tail, _ = tail_cells(base)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    ids = make_subset(a.n_mol, a.seed)
    (out / 'subset_ids.json').write_text(json.dumps(ids))
    rec(event='start', base=a.base, n_mol=a.n_mol, seed=a.seed, tail_from=i_tail)
    client = NotebookClient(base, timeout=a.cell_timeout, kernel_name='python3', allow_errors=False,
                            resources={'metadata': {'path': str(WORK)}})
    try:
        with client.setup_kernel():
            for i, cell in enumerate(base.cells[:i_tail]):
                if cell.cell_type != 'code':
                    continue
                t0 = time.time()
                try:
                    client.execute_cell(cell, i)
                    rec(event='cell', i=i, s=round(time.time() - t0, 1), ok=True)
                except Exception as e:
                    rec(event='cell', i=i, s=round(time.time() - t0, 1), ok=False, err=repr(e)[:2000])
                    raise
                finally:
                    nbformat.write(base, out / 'executed_base_partial.ipynb')
            client.execute_cell(nbformat.v4.new_code_cell(
                "import pickle\npickle.dump(_C2_E160_STATE, open('/workspace/p9_e160_state.pkl', 'wb'))"), i_tail)
            snap = out / 'submission_post_e160.csv'
            shutil.copy2(WORK / 'submission.csv', snap)
            before = {p.name for p in WORK.iterdir()}
            for vpath in a.variants:
                name = Path(vpath).stem
                vnb = nbformat.read(vpath, as_version=4)
                _, tail = tail_cells(vnb)
                for mode in ('shipped', 'open', 'strict'):
                    shutil.copy2(snap, WORK / 'submission.csv')
                    for p in WORK.iterdir():
                        if p.name not in before and p.is_file():
                            p.unlink()
                    d = out / name / mode; d.mkdir(parents=True, exist_ok=True)
                    pre = nbformat.v4.new_code_cell('IS_RERUN = False' if mode == 'strict' else 'IS_RERUN = True')
                    client.execute_cell(pre, i_tail)
                    texts, ok, err = [], True, None
                    t0 = time.time()
                    try:
                        for tc in tail:
                            src = ''.join(tc.source)
                            cell = nbformat.v4.new_code_cell(open_guards(src) if mode == 'open' else src)
                            client.execute_cell(cell, i_tail)
                            texts.append(''.join(o.get('text', '') for o in cell.outputs if o.get('output_type') == 'stream'))
                    except Exception as e:
                        ok, err = False, repr(e)[:3000]
                    finally:
                        client.execute_cell(nbformat.v4.new_code_cell('IS_RERUN = True'), i_tail)
                    txt = '\n'.join(texts)
                    (d / 'stdout.txt').write_text(txt + ('\n' + err if err else ''))
                    shutil.copy2(WORK / 'submission.csv', d / 'submission.csv')
                    for f in list(WORK.glob('p8_*')) + list(WORK.glob('p9_*')) + list(WORK.glob('c2*')) + list(WORK.glob('neon17*')):
                        shutil.copy2(f, d / f.name)
                    fails = [m for m in FAIL_MARKERS if m in txt]
                    rec(event='variant', name=name, mode=mode, ok=ok, fail_markers=fails, err=err, s=round(time.time() - t0, 1))
    finally:
        restore()
        rec(event='end')


if __name__ == '__main__':
    main()
