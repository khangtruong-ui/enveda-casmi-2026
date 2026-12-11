"""Phase 9 copy (control = submission_6, Phase 9 tags). Summarize a run_variants_local.py run: per variant and mode, lists / rank-1 changed vs the control
(submission_6, same mode), what each Phase 8 cell and the swap reported, fail-closed markers, and verify_submission.

Usage: python phase8/scripts/summarize_run.py /workspace/p8run [--json results/phase8_local_run.json]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd


def lists(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: x.split(';') for m, x in zip(d.molecule_id, d.smiles)}


def grab(txt, tag):
    out = []
    for line in txt.splitlines():
        if line.startswith(tag):
            m = re.search(r'(\{.*\})\s*$', line)
            out.append(line[:400] if not m else line[:len(tag) + 60] + ' ' + m.group(1)[:600])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--json')
    a = ap.parse_args()
    run = Path(a.run)
    ids = json.loads((run / 'subset_ids.json').read_text())
    sample = run / 'sample_subset.csv'
    pd.DataFrame({'molecule_id': ids, 'smiles': ['C'] * len(ids)}).to_csv(sample, index=False)
    log = [r for r in map(json.loads, open(run / 'run_log.jsonl')) if r.get('event') in ('variant', 'cell')]
    res = {}
    for mode in ('shipped', 'open', 'strict'):
        ctrl = lists(run / 'submission_6' / mode / 'submission.csv')
        for vdir in sorted(p for p in run.iterdir() if p.is_dir() and p.name.startswith('submission_')):
            d = vdir / mode
            if not (d / 'submission.csv').exists():
                continue
            L = lists(d / 'submission.csv')
            txt = (d / 'stdout.txt').read_text()
            v = subprocess.run([sys.executable, '-m', 'src.verify_submission', '--submission', str(d / 'submission.csv'),
                                '--sample', str(sample)], capture_output=True, text=True)
            r = dict(changed_vs_ctrl=sum(L[m] != ctrl[m] for m in ctrl), rank1_vs_ctrl=sum(L[m][0] != ctrl[m][0] for m in ctrl),
                     fail_markers=[k for k in ('failed in the scoring rerun', 'failed in scoring rerun', 'Traceback', 'unexpected error', 'WARN: model') if k in txt],
                     verify_ok=v.returncode == 0,
                     unlock=grab(txt, '[p8-unlock]') + grab(txt, '[p8_unlock]') + grab(txt, '[p9_unlock_weak]'), dedup=grab(txt, '[p8-dedup]'),
                     neon=grab(txt, '[neon17_cell39]') + grab(txt, '[neon17_12arch_fdb]'), strat=grab(txt, '[strat]'),
                     swap=[s for s in grab(txt, '[c2') if 'fires' in s or 'NO CHANGE' in s or 'dry run' in s][:3])
            res.setdefault(vdir.name, {})[mode] = r
    for name, modes in sorted(res.items(), key=lambda t: int(t[0].split('_')[1])):
        print(f'== {name}')
        for mode, r in modes.items():
            print(f'  {mode:8s} changed {r["changed_vs_ctrl"]:3d}  rank1 {r["rank1_vs_ctrl"]:3d}  verify {"OK" if r["verify_ok"] else "FAIL"}'
                  f'  fail_markers {r["fail_markers"]}')
            for k in ('unlock', 'dedup', 'strat', 'swap', 'neon'):
                for s in r[k]:
                    print('     ', s[:300])
    if a.json:
        json.dump(dict(run=str(run), n_mol=len(ids), variants=res, log=log), open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
