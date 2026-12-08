"""Phase 6: build LB-arm variants of the public 0.531 notebook (sanpier/casmi26-lb-0-531-neural-rank-1-swap).

Only the last pipeline cell (the C2 neural rank-1 swap) is patched. The patch generalises the single
`C2_ARM`/`C2_CAP` pair to a dict `C2_ARMS = {arm: cap}` so several arms can fire in one run, and adds
`C2_B_SKIP_WEAK`, which keeps arm b (ICE-covered lists) off the STRAT weak group (the lists STRAT
deliberately reverts to their pre-overlay snapshot because late re-rankers hurt them on the LB).

`C2_ARMS = {'a': 15}` reproduces the scored 0.531 behaviour exactly (checked by tests in
`src/test_phase6_swap.py`).

Usage:
    python -m src.build_phase6_variants --base phase6/base_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb \
        --meta phase6/base_0531/kernel-metadata.json --out-dir <dir> --owner <kaggle user> [--submission-out submission.ipynb]
"""
import argparse
import copy
import json
import os

SWAP_MARK = '# ===== ours (7 Dec, real attempt from council branch C2, arm a): NEURAL RANK-1 SWAP on the 0.527 ====='

REPLACEMENTS = [
    ("C2_ARM = 'a'\nC2_CAP = {'a': 15, 'b': 15, 'c': 25}.get(C2_ARM, 25)",
     "C2_ARMS = {'a': 15}          # phase 6: arm -> cap; every listed arm writes (a and b are disjoint: ICE-blind vs ICE-covered)\n"
     "C2_B_SKIP_WEAK = True        # phase 6: arm b never fires on the STRAT weak group (STRAT reverts late stages there)\n"
     "C2_ARM = ''.join(sorted(C2_ARMS))\n"
     "C2_CAP = max(C2_ARMS.values())"),
    ("        assert C2_ARM in ('a', 'b', 'c'), C2_ARM\n",
     "        assert C2_ARMS and set(C2_ARMS) <= {'a', 'b'}, C2_ARMS\n"),
    ("                if arm == C2_ARM or not rerun:",
     "                if arm == 'a' or not rerun:              # phase 6: an arm-b failure in the rerun only drops arm b"),
    ("            fires[arm], stats[arm] = e[:C2_CAP], dict(s, eligible=len(e), fired=min(len(e), C2_CAP))\n",
     "            fires[arm], stats[arm] = e, dict(s, eligible=len(e))\n"),
    ("        sets = {a: {e['mid'] for e in fires[a]} for a in fires}\n",
     "        if 'b' in C2_ARMS and C2_B_SKIP_WEAK:\n"
     "            if wk is None:                           # cannot guard arm b: drop it (raise in the commit)\n"
     "                if not rerun:\n"
     "                    raise RuntimeError('weak group unavailable: arm b cannot be guarded')\n"
     "                stats['b']['dropped'] = 'weak group unavailable'\n"
     "                fires['b'] = []\n"
     "            else:\n"
     "                stats['b']['weak_skipped'] = sum(e['mid'] in wk for e in fires['b'])\n"
     "                fires['b'] = [e for e in fires['b'] if e['mid'] not in wk]\n"
     "        for a in fires:\n"
     "            cap = C2_ARMS.get(a, 25)\n"
     "            fires[a] = fires[a][:cap]\n"
     "            stats[a]['fired'] = len(fires[a])\n"
     "        sets = {a: {e['mid'] for e in fires[a]} for a in fires}\n"),
    ("        sel = fires[C2_ARM]\n",
     "        sel = [e for a in sorted(C2_ARMS) for e in fires[a]]\n"
     "        assert len({e['mid'] for e in sel}) == len(sel), 'arms overlap'\n"),
]

assert_once = lambda src, old: src.count(old) == 1 or (_ for _ in ()).throw(AssertionError(old[:80]))


def patch_swap(src, arms, skip_weak=True):
    for old, new in REPLACEMENTS:
        assert_once(src, old)
        src = src.replace(old, new)
    src = src.replace("C2_ARMS = {'a': 15}", f"C2_ARMS = {arms!r}", 1)
    if not skip_weak:
        src = src.replace('C2_B_SKIP_WEAK = True', 'C2_B_SKIP_WEAK = False', 1)
    return src


def swap_index(nb):
    hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and SWAP_MARK in ''.join(c['source'])]
    assert len(hits) == 1, hits
    return hits[0]


PREFLIGHT = """# Phase 6 pre-flight (report only): are the inputs this notebook needs attached? Never raises, so a
# mount-layout difference cannot break the scoring rerun; the pipeline cells assert on what they actually load.
REQUIRED_SOURCES = %r
def verify_kaggle_inputs(root='/kaggle/input', sources=REQUIRED_SOURCES):
    import os
    names = set()
    for dp, dns, _ in os.walk(root):
        if dp[len(root):].count(os.sep) >= 3:
            dns[:] = []
        names.update(dns)
    missing = [s for s in sources if s.split('/')[-1] not in names]
    print(f'[preflight] {len(sources) - len(missing)}/{len(sources)} sources found' + (f'; MISSING: {missing}' if missing else ''), flush=True)
    return missing
try:
    verify_kaggle_inputs()
except Exception as _pf_e:
    print('[preflight] check skipped:', repr(_pf_e), flush=True)
"""


def build(base_nb, arms, skip_weak=True, preflight_sources=None):
    nb = copy.deepcopy(base_nb)
    if preflight_sources:
        src_pf = PREFLIGHT % (list(preflight_sources),)
        compile(src_pf, 'preflight', 'exec')
        first = next(j for j, c in enumerate(nb['cells']) if c['cell_type'] == 'code')
        nb['cells'].insert(first, dict(cell_type='code', id='p6-preflight', execution_count=None, metadata={}, outputs=[],
                                       source=src_pf.splitlines(keepends=True)))
    i = swap_index(nb)
    src = patch_swap(''.join(nb['cells'][i]['source']), arms, skip_weak)
    compile(src, 'swap', 'exec')
    nb['cells'][i]['source'] = src.splitlines(keepends=True)
    nb['cells'][i]['outputs'] = []
    return nb


VARIANTS = {
    # name: (arms, kaggle slug suffix, title)
    'S1_a30': ({'a': 30}, 'casmi26-p6-s1-swap-a30', 'CASMI26 P6 S1 swap a30'),
    'S2_a15b15': ({'a': 15, 'b': 15}, 'casmi26-p6-s2-swap-a15-b15', 'CASMI26 P6 S2 swap a15 b15'),
    'S3_a30b15': ({'a': 30, 'b': 15}, 'casmi26-p6-s3-swap-a30-b15', 'CASMI26 P6 S3 swap a30 b15'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--meta', required=True, help='kernel-metadata.json of the base kernel (dataset sources)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--owner', required=True)
    ap.add_argument('--submission-out', help='also write the repo submission.ipynb (C2_ARMS from --submission-arms, with preflight)')
    ap.add_argument('--submission-arms', default="{'a': 15}")
    a = ap.parse_args()
    base = json.load(open(a.base))
    meta0 = json.load(open(a.meta))
    for name, (arms, slug, title) in VARIANTS.items():
        d = os.path.join(a.out_dir, name)
        os.makedirs(d, exist_ok=True)
        nb = build(base, arms)
        fn = slug + '.ipynb'
        json.dump(nb, open(os.path.join(d, fn), 'w'), indent=1, ensure_ascii=False)
        meta = {k: meta0[k] for k in ('language', 'kernel_type', 'enable_gpu', 'enable_tpu', 'enable_internet', 'dataset_sources',
                                      'kernel_sources', 'competition_sources', 'model_sources', 'machine_shape') if k in meta0}
        meta.update(id=f'{a.owner}/{slug}', title=title, code_file=fn, is_private=True, keywords=[])
        json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
        print(name, arms, '->', d)
    if a.submission_out:
        import ast
        arms = ast.literal_eval(a.submission_arms)
        srcs = meta0['dataset_sources'] + meta0.get('kernel_sources', []) + meta0.get('competition_sources', [])
        json.dump(build(base, arms, preflight_sources=srcs), open(a.submission_out, 'w'), indent=1, ensure_ascii=False)
        print('submission notebook', arms, '->', a.submission_out)


if __name__ == '__main__':
    main()
