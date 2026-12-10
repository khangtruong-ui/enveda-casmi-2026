#!/usr/bin/env python3
"""Check that hand-off notebooks pin the inputs the 0.531 pipeline needs and carry the strict pre-flight cell.

    python3 .agents/skills/kaggle-offline-packaging/scripts/check_pinned_inputs.py submission/submission_1.ipynb ... \
        [--base-meta phase6/base_0531/kernel-metadata.json]

For each notebook: (1) metadata.kaggle.dataSources has >= 25 entries (competition + 23 datasetVersion + kernelVersion),
isGpuEnabled true, isInternetEnabled false; (2) a code cell id 'p7-preflight' that RAISES on missing inputs and lists
every slug of the base kernel-metadata; (3) the sibling phase7/kernels/<name>/kernel-metadata.json (if present) lists the
same dataset_sources as the base. Exit 1 on any failure. Does not touch Kaggle.
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebooks', nargs='+')
    ap.add_argument('--base-meta', default='phase6/base_0531/kernel-metadata.json')
    a = ap.parse_args()
    base = json.load(open(a.base_meta))
    slugs = base['dataset_sources'] + base.get('kernel_sources', []) + base.get('competition_sources', [])
    bad = 0
    for path in a.notebooks:
        nb = json.load(open(path))
        errs = []
        k = nb.get('metadata', {}).get('kaggle', {})
        ds = k.get('dataSources', [])
        if len(ds) < 25:
            errs.append(f'only {len(ds)} pinned dataSources (< 25)')
        if not k.get('isGpuEnabled') or k.get('isInternetEnabled'):
            errs.append('GPU must be on and internet off in metadata.kaggle')
        pf = [c for c in nb['cells'] if c.get('id') == 'p7-preflight']
        if not pf:
            errs.append('no strict pre-flight cell (id p7-preflight)')
        else:
            src = ''.join(pf[0]['source'])
            if 'raise RuntimeError' not in src:
                errs.append('pre-flight does not raise')
            miss = [s for s in slugs if s not in src]
            if miss:
                errs.append(f'pre-flight lacks {miss}')
        name = os.path.splitext(os.path.basename(path))[0]
        km = os.path.join('phase7', 'kernels', name, 'kernel-metadata.json')
        if os.path.isfile(km):
            ks = json.load(open(km)).get('dataset_sources', [])
            if set(ks) != set(base['dataset_sources']):
                errs.append(f'{km} dataset_sources differ from base: {sorted(set(base["dataset_sources"]) ^ set(ks))}')
        size = os.path.getsize(path)
        if size >= 1_048_576:
            errs.append(f'size {size} B >= 1 MiB')
        print(('FAIL ' if errs else 'ok   ') + path, '; '.join(errs), f'({len(ds)} pinned, {size} B)')
        bad += bool(errs)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
