"""Phase 8 (2026-12-10): eight bolder hand-off notebooks (submission/submission_5..12) on the verified 0.531 base.

Why: every public one-knob test of the 0.531 swap (cap 20/40, arm b, arm c, library guard 0.70/0.95, 3-of-4 scorers;
banany338's ledger) scored exactly 0.531, because each touches one or two of the ~130 public molecules. The Phase 7
notebooks (submission_1..4) are the same kind of change. Phase 8 changes how rank 1 is decided on many lists at once,
so a variant can actually move the public score (up or down). Every change sits AFTER the six-model e160 fusion: no
stage is re-run, no new input is needed, Kaggle runtime grows by seconds, and any error in the scoring rerun keeps the
0.531 list (fail closed).

Levers (each one a knob in the notebook's cells; see VARIANTS):
  UNLOCK  new cell after the e160 fusion. e160 locks rank 1 (KEEP1) and fuses only ranks 2-25. The unlock re-runs
          the same fusion (GLACIER's gl_fuse.rerank_multi, the e160 member scores and weights) over the full top 25
          with the scorer block scaled by W. When the fused order puts a same-formula isomer with another InChIKey-14
          above the leader, that isomer becomes rank 1 and the old leader rank 2 (hedge). With W = 1 a two-member
          group can never flip (z = +-1: the rank prior and the scorers tie at best), so W = 1.5 needs a weighted
          scorer agreement > 83 %, W = 3 > 67 %. Lists with a library match >= 0.825 and (by default) the STRAT weak
          group are skipped.
  SWAP    the 0.531 neural rank-1 swap (Phase 6 patch: C2_ARMS = {arm: cap}); 'all' = arms a and b uncapped.
  STRAT   STRAT_ON False: the late re-rankers also act on the weak group.
  WEAK    P8_WEAK_ALL_MODES: the STRAT weak group is no longer positive-mode only.
  DEDUP   (tested, NOT shipped: 0 shared rank-1 keys in 80 visible lists, so it would almost surely tie) new end cell:
          lists sharing a rank-1 InChIKey-14 keep it only where it is strongest; elsewhere ranks 1 and 2 trade places.

Usage:
    python -m src.build_phase8_notebooks --base submission_1.ipynb --meta phase6/base_0531/kernel-metadata.json \
        --out-dir submission --owner khangtruong1108
"""
import argparse
import copy
import json
import os

from src.build_phase6_variants import patch_swap, swap_index

UNLOCK_MARK = '# ===== ours (Phase 8): RANK-1 UNLOCK of the six-model isomer fusion ====='
UNLOCK_CELL = UNLOCK_MARK + '''
# e160 fuses the same-formula isomers of ranks 2-25 with ICEBERG, GLACIER, V10, V9, V7-CrossPhys and V11 but locks rank 1
# (KEEP1). This cell re-runs that fusion (gl_fuse.rerank_multi, e160's member scores and per-branch weights, nothing is
# re-simulated) over the whole top 25 with the scorer block scaled by P8_UNLOCK_W. If the fused order puts a same-formula
# isomer with another InChIKey-14 first, it becomes rank 1 and the old leader rank 2; every other rank is unchanged.
# z of the rank prior is +-1 in a two-member group, so W = 1 can never flip it; W = 1.5 needs > 83 pct of the weighted
# scorers to agree, W = 3 > 67 pct. Skips lists with a library match >= P8_UNLOCK_LIB_GUARD and (P8_UNLOCK_SKIP_WEAK) the
# STRAT weak group. Commit run: dry run (raises on code errors, writes p8_unlock_dryrun.csv). Scoring rerun: any error
# keeps submission.csv byte-identical.
P8_UNLOCK_W = %(w)r
P8_UNLOCK_LIB_GUARD = %(guard)r
P8_UNLOCK_SKIP_WEAK = %(skip_weak)r
P8_UNLOCK_CAP = %(cap)r


def _p8u_run(work='/kaggle/working', g=None):
    import collections, json, math, os, time
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = time.time()
    if rerun and (t0 - float(g.get('NB_T0', t0))) / 3600 > 8.80:          # as the 0.531 swap: too late in the session
        print('[p8-unlock] session past 8.80 h: submission.csv kept', flush=True)
        return None
    S = g.get('_C2_E160_STATE')
    assert isinstance(S, dict) and (S.get('_audit') or {}).get('status') == 'applied', 'e160 state unusable'
    import gl_fuse
    te = rdMolStandardize.TautomerEnumerator()
    fcache, kcache = {}, {}

    def formula(s):
        if s not in fcache:
            m = Chem.MolFromSmiles(s) if s else None
            fcache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ''
        return fcache[s]

    def key(s):
        if s not in kcache:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                kcache[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                kcache[s] = None
        return kcache[s]

    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    lm = {}
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.isfile(ev):
        lm = {str(k): float(v) for k, v in pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max().items()}
    weak = set()
    if P8_UNLOCK_SKIP_WEAK:
        weak = set(g['_weak_group'](work))
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    N = [S.get(n) or {} for n in ('_v10_out', '_v9_out', '_cp_out', '_v11_out')]
    st, fires = collections.Counter(), []
    for mid, x in zip(sub.molecule_id.astype(str), sub.smiles):
        L = [t for t in x.split(';') if t]
        top = L[:25]
        if len(top) < 2 or len(set(top)) != len(top):
            continue
        st['lists'] += 1
        if P8_UNLOCK_LIB_GUARD is not None and lm.get(mid, 0.0) >= P8_UNLOCK_LIB_GUARD:
            st['lib_guarded'] += 1
            continue
        if mid in weak:
            st['weak_skipped'] += 1
            continue
        di, dg = ice.get(mid) or {}, gl.get(mid) or {}
        hi, hg = any(v is not None for v in di.values()), any(v is not None for v in dg.values())
        N4 = [d.get(mid) or {} for d in N]
        if hi and hg:
            sd, lams = [di, dg] + N4, [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
        elif hi or hg:
            sd, lams = [di if hi else dg] + N4, [0.34, 0.26, 0.14, 0.14, 0.12]
        else:
            sd, lams = N4, [0.48, 0.22, 0.16, 0.14]
        if not any(sd):
            st['unscored'] += 1
            continue
        fl = formula(top[0])
        if not fl or not any(formula(s) == fl for s in top[1:]):
            st['no_isomer'] += 1
            continue
        fms = [formula(s) for s in top]
        order = gl_fuse.rerank_multi(top, None, [1.0 / (i + 1) for i in range(len(top))], fms, sd,
                                     [P8_UNLOCK_W * l for l in lams], top_n=len(top), min_covered=2)
        assert sorted(order) == list(range(len(top)))
        j = order[0]
        if j == 0:
            st['leader_kept'] += 1
            continue
        c = top[j]
        kl, kc = key(top[0]), key(c)
        if kl is None or kc is None or kl == kc or formula(c) != fl:
            st['same_key'] += 1
            continue
        st['eligible'] += 1
        fires.append((mid, top[0], c, j + 1))
    fires = fires[:P8_UNLOCK_CAP]
    picks = {m: (l, c) for m, l, c, _ in fires}

    def swap(m, x):
        if m not in picks:
            return x
        L = [t for t in x.split(';') if t]
        lead, chal = picks[m]
        assert L[0] == lead and chal in L[1:25]
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])

    res = sub.assign(smiles=[swap(str(m), x) for m, x in zip(sub.molecule_id, sub.smiles)])
    for a, b in zip(sub.smiles, res.smiles):
        assert collections.Counter(a.split(';')) == collections.Counter(b.split(';'))
    changed = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert changed == len(picks)
    audit = dict(w=P8_UNLOCK_W, lib_guard=P8_UNLOCK_LIB_GUARD, skip_weak=P8_UNLOCK_SKIP_WEAK, rerun=rerun, stats=dict(st),
                 changed=changed, from_rank=dict(collections.Counter(r for *_, r in fires)), seconds=round(time.time() - t0, 1))
    json.dump(dict(audit, fired=[dict(mid=m, lead=l, chal=c, rank=r) for m, l, c, r in fires]),
              open(os.path.join(work, 'p8_unlock_audit.json'), 'w'), indent=1)
    if not rerun:
        res.to_csv(os.path.join(work, 'p8_unlock_dryrun.csv'), index=False)
        print('[p8-unlock] commit dry run (submission.csv unchanged):', json.dumps(audit), flush=True)
        return audit
    if changed:
        sub.to_csv(os.path.join(work, 'submission_pre_p8unlock.csv'), index=False)
        res.to_csv(sub_path + '.p8u_tmp', index=False)
        os.replace(sub_path + '.p8u_tmp', sub_path)
    print('[p8-unlock] applied:', json.dumps(audit), flush=True)
    return audit


try:
    _p8u_run()
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[p8-unlock] failed in the scoring rerun: submission.csv kept', flush=True)
'''

DEDUP_MARK = '# ===== ours (Phase 8): CROSS-LIST RANK-1 DEDUP ====='
DEDUP_CELL = DEDUP_MARK + '''
# Each test molecule is a different compound, so two lists cannot both be right with the same structure at rank 1.
# When k lists share a rank-1 InChIKey-14, the list where that leader is strongest keeps it; in every other list the
# leader and rank 2 trade places (the leader stays in the list as the rank-2 hedge). Strength = library match of the
# list, then the leader's rank in the pre-overlay snapshot (earlier = stronger), then a stable id order. Runs last;
# commit run = dry run; any error in the scoring rerun keeps submission.csv.
P8_DEDUP_ON = True


def _p8d_run(work='/kaggle/working', g=None):
    import collections, json, os, time
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = time.time()
    if rerun and (t0 - float(g.get('NB_T0', t0))) / 3600 > 8.85:
        print('[p8-dedup] session past 8.85 h: submission.csv kept', flush=True)
        return None
    te = rdMolStandardize.TautomerEnumerator()
    kc = {}

    def key(s):
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                kc[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                kc[s] = None
        return kc[s]

    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    lm = {}
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.isfile(ev):
        lm = {str(k): float(v) for k, v in pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max().items()}
    pre = {}
    pp = os.path.join(work, 'submission_pre_overlay.csv')
    if os.path.isfile(pp):
        d = pd.read_csv(pp, dtype=str, keep_default_na=False)
        pre = {str(m): [t for t in x.split(';') if t] for m, x in zip(d.molecule_id, d.iloc[:, 1])}
    lists = {str(m): [t for t in x.split(';') if t] for m, x in zip(sub.molecule_id, sub.smiles)}
    groups = collections.defaultdict(list)
    for m, L in lists.items():
        k = key(L[0]) if L else None
        if k:
            groups[k].append(m)

    def strength(m):
        L, P = lists[m], pre.get(m, [])
        r = P.index(L[0]) if L[0] in P[:25] else 99
        return (-lm.get(m, 0.0), r, m)

    picks = {}
    for k, ms in groups.items():
        if len(ms) < 2:
            continue
        for m in sorted(ms, key=strength)[1:]:
            L = lists[m]
            if len(L) >= 2 and key(L[1]) and key(L[1]) != k:
                picks[m] = True
    new = []
    for m, x in zip(sub.molecule_id.astype(str), sub.smiles):
        L = [t for t in x.split(';') if t]
        new.append(';'.join([L[1], L[0]] + L[2:]) if m in picks else x)
    res = sub.assign(smiles=new)
    for a, b in zip(sub.smiles, res.smiles):
        assert collections.Counter(a.split(';')) == collections.Counter(b.split(';'))
    audit = dict(rerun=rerun, shared_leaders=sum(len(v) > 1 for v in groups.values()),
                 lists_in_shared=sum(len(v) for v in groups.values() if len(v) > 1), changed=len(picks),
                 seconds=round(time.time() - t0, 1))
    json.dump(dict(audit, fired=sorted(picks)), open(os.path.join(work, 'p8_dedup_audit.json'), 'w'), indent=1)
    if not rerun:
        res.to_csv(os.path.join(work, 'p8_dedup_dryrun.csv'), index=False)
        print('[p8-dedup] commit dry run (submission.csv unchanged):', json.dumps(audit), flush=True)
        return audit
    if picks:
        sub.to_csv(os.path.join(work, 'submission_pre_p8dedup.csv'), index=False)
        res.to_csv(sub_path + '.p8d_tmp', index=False)
        os.replace(sub_path + '.p8d_tmp', sub_path)
    print('[p8-dedup] applied:', json.dumps(audit), flush=True)
    return audit


if P8_DEDUP_ON:
    try:
        _p8d_run()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[p8-dedup] failed in the scoring rerun: submission.csv kept', flush=True)
'''

WEAK_MARK = '# ===== Ours: the weak group (helper) ====='
WEAK_ALL_MODES_NOTE = '''# Phase 8: P8_WEAK_ALL_MODES = True drops the positive-mode-only condition, so library-free lists whose rank 1 the external
# library left alone are 'weak' in negative and mixed mode too (STRAT gives them their pre-overlay list; the arm-b swap and
# the unlock skip them). ishankarnick's probes (answer at rank 1 or absent) were measured on positive mode only.
P8_WEAK_ALL_MODES = True
'''
STRAT_MARK = '# ===== Ours (STRAT): the late stages by molecule group ====='
PROOF_MARK = 'import csv as _v66ag_csv, json as _v66ag_json'
ALL = 400   # the hidden test has 400 molecules: an arm capped at 400 is uncapped


def _code(src, cid):
    compile(src, cid, 'exec')
    return dict(cell_type='code', id=cid, execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def _find(nb, mark):
    hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and ''.join(c['source']).startswith(mark)]
    assert len(hits) == 1, (mark, hits)
    return hits[0]


def _sub(nb, i, old, new):
    s = ''.join(nb['cells'][i]['source'])
    assert s.count(old) == 1, old
    s = s.replace(old, new)
    compile(s, f'cell{i}', 'exec')
    nb['cells'][i]['source'] = s.splitlines(keepends=True)


def build(base, arms=None, unlock=None, strat_on=True, swap_guard=0.825, b_skip_weak=True, dedup=False, weak_all_modes=False, note=''):
    """base: the Phase 7 submission_1 notebook (0.531 verbatim + pinned inputs + strict pre-flight)."""
    nb = copy.deepcopy(base)
    if arms is not None:
        i = swap_index(nb)
        src = patch_swap(''.join(nb['cells'][i]['source']), arms, skip_weak=b_skip_weak)
        if swap_guard != 0.825:
            old = 'C2_LIB_GUARD = 0.825'
            assert src.count(old) == 1
            src = src.replace(old, f'C2_LIB_GUARD = {swap_guard!r}')
        compile(src, 'swap', 'exec')
        nb['cells'][i]['source'] = src.splitlines(keepends=True)
    if weak_all_modes:
        i = _find(nb, WEAK_MARK)
        _sub(nb, i, "        if not lm.get(m, 0.0) >= lib_tau and r1(pr.get(m, x0)) == r1(cur.get(m, x0)) and bool(po.get(m, False)):",
             "        if not lm.get(m, 0.0) >= lib_tau and r1(pr.get(m, x0)) == r1(cur.get(m, x0)) and (P8_WEAK_ALL_MODES or bool(po.get(m, False))):")
        _sub(nb, i, WEAK_MARK + '\n', WEAK_MARK + '\n' + WEAK_ALL_MODES_NOTE)
    if not strat_on:
        _sub(nb, _find(nb, STRAT_MARK), 'STRAT_ON = True', 'STRAT_ON = False   # Phase 8: the late re-rankers also act on the weak group')
    if unlock is not None:
        u = dict(w=1.5, guard=0.825, skip_weak=True, cap=ALL)
        u.update(unlock)
        # after the weak-group helper (the unlock reads it), before STRAT and the swap
        nb['cells'].insert(_find(nb, STRAT_MARK), _code(UNLOCK_CELL % u, 'p8-unlock'))
    if dedup:
        nb['cells'].insert(_find(nb, PROOF_MARK), _code(DEDUP_CELL, 'p8-dedup'))
    if note:
        nb['cells'].insert(0, dict(cell_type='markdown', id='p8-note', metadata={}, source=note.splitlines(keepends=True)))
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    return nb


NOTE = """## Phase 8 hand-off notebook: `{name}`
Base: the public **0.531** notebook (sanpier/casmi26-lb-0-531-neural-rank-1-swap) as in `submission_1` (pinned inputs,
strict pre-flight), changed only after the six-model fusion: {change}

Why bolder than submission_1..4: every public swap-knob test on 0.531 tied at 0.531 (each moves 1-2 public molecules).
This variant changes how rank 1 is decided on many lists, so its public score can differ. All changes fail closed in the
scoring rerun (any error keeps the 0.531 list). **Attach all inputs (the first code cell raises if one is missing).**
"""

# name, slug, title, build kwargs, change text
VARIANTS = [
    ('submission_5', 'casmi26-p8-s5-unlock15', 'CASMI26 P8 s5 unlock15',
     dict(unlock=dict(w=1.5)),
     'rank-1 UNLOCK of the six-model fusion at scorer weight 1.5 (> 83 % weighted scorer agreement flips a 2-isomer group; '
     'old leader to rank 2), non-weak lists without a library match >= 0.825; then the 0.531 swap (arm a, cap 15).'),
    ('submission_6', 'casmi26-p8-s6-unlock30', 'CASMI26 P8 s6 unlock30',
     dict(unlock=dict(w=3.0)),
     'rank-1 UNLOCK at scorer weight 3.0 (> 67 % weighted agreement), same guards; then the 0.531 swap.'),
    ('submission_7', 'casmi26-p8-s7-swapall', 'CASMI26 P8 s7 swap all',
     dict(arms={'a': ALL, 'b': ALL}),
     'neural rank-1 swap with arms a (ICE-blind) and b (ICE-covered, not on the weak group) UNCAPPED (every list where all '
     'four neural scorers agree and, for b, the e160 fused margin is positive), library guard 0.825.'),
    ('submission_8', 'casmi26-p8-s8-unlock15-swapall', 'CASMI26 P8 s8 unlock15 swapall',
     dict(unlock=dict(w=1.5), arms={'a': ALL, 'b': ALL}),
     'submission_5 (unlock 1.5) + submission_7 (swap a+b uncapped).'),
    ('submission_9', 'casmi26-p8-s9-strat-off', 'CASMI26 P8 s9 STRAT off',
     dict(strat_on=False),
     'STRAT off: the weak group keeps its final list (overlay, AN2 and the six-model fusion act there too); 0.531 swap unchanged.'),
    ('submission_10', 'casmi26-p8-s10-allin', 'CASMI26 P8 s10 all in',
     dict(strat_on=False, unlock=dict(w=3.0, skip_weak=False), arms={'a': ALL, 'b': ALL}, b_skip_weak=False),
     'maximum neural/forward authority over rank 1: STRAT off, unlock 3.0 on all lists without a library match, swap a+b '
     'uncapped (b also on the weak group).'),
    ('submission_11', 'casmi26-p8-s11-unlock30-swapall', 'CASMI26 P8 s11 unlock30 swapall',
     dict(unlock=dict(w=3.0), arms={'a': ALL, 'b': ALL}),
     'submission_6 (unlock 3.0) + submission_7 (swap a+b uncapped); = submission_10 with STRAT on and the weak group protected.'),
    ('submission_12', 'casmi26-p8-s12-weak-all-modes', 'CASMI26 P8 s12 weak all modes',
     dict(weak_all_modes=True),
     'the STRAT weak group also takes negative/mixed-mode lists (no library match, external library left rank 1 alone): '
     'those lists get their pre-overlay list back; 0.531 swap unchanged.'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='submission_1.ipynb (Phase 7)')
    ap.add_argument('--meta', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--owner', required=True)
    ap.add_argument('--kernels-dir', default='phase8/kernels')
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    base = json.load(open(a.base))
    meta0 = json.load(open(a.meta))
    os.makedirs(a.out_dir, exist_ok=True)
    for name, slug, title, kw, change in VARIANTS:
        if a.only and name not in a.only:
            continue
        nb = build(base, note=NOTE.format(name=name, change=change), **kw)
        txt = json.dumps(nb, indent=1, ensure_ascii=False)
        assert len(txt.encode()) < 1_000_000, f'{name}: {len(txt.encode())} B'
        fn = name + '.ipynb'
        open(os.path.join(a.out_dir, fn), 'w').write(txt)
        d = os.path.join(a.kernels_dir, name)
        os.makedirs(d, exist_ok=True)
        meta = {k: meta0[k] for k in ('language', 'kernel_type', 'enable_gpu', 'enable_tpu', 'enable_internet',
                                      'kernel_sources', 'competition_sources', 'model_sources', 'machine_shape') if k in meta0}
        meta.update(id=f'{a.owner}/{slug}', title=title, code_file=fn, is_private=True, keywords=[],
                    dataset_sources=list(meta0['dataset_sources']))
        json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
        print(f'{name}: {kw} size={len(txt.encode())} B')


if __name__ == '__main__':
    main()
