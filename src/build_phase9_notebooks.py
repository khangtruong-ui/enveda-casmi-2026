"""Phase 9 (2026-12-11): sixteen bold hand-off notebooks on the best scored notebook, submission_6 (public LB 0.535).

Kaggle ledger of the Phase 7/8 notebooks (kernel khangtruong1108/submission, versions matched by code signature):
  V6-V9  = submission_1..4 (0.531 base, swap caps)        0.531 each
  V10    = submission_5  UNLOCK W 1.5                       0.531
  V11    = submission_6  UNLOCK W 3.0                       0.535   <- base of Phase 9
  V12    = submission_7  SWAP a+b uncapped                  0.527
  V13    = submission_8  UNLOCK 1.5 + SWAP uncapped         0.527
So: more authority for the six-model same-formula fusion over rank 1 helped (+0.004), more authority for the
unanimous-neural swap hurt (-0.004). Phase 9 pushes the first lever further and adds one new signal.

Levers (all after the six-model e160 fusion; every new path fails closed in the scoring rerun):
  UNLOCK dose / scope (the s6 cell, generalised; with the P9 knobs at their defaults it is the s6 cell byte for byte in
         behaviour, unit-tested in src/test_phase9_cells.py):
         P8_UNLOCK_W          scorer-block weight (s6: 3.0)
         P8_UNLOCK_LIB_GUARD  library guard (s6: 0.825)
         P9_UNLOCK_FULL       write the whole fused order of each same-formula group (ranks 2-25 too, at weight W),
                              not only the rank-1 swap; a displaced leader is still hedged at rank 2
         P9_UNLOCK_XFORM      one group over the whole top 25 (cross-formula), not only same-formula isomers
         P9_UNLOCK_WEAK_POST  a second unlock pass after STRAT on the STRAT weak group only
  SWAP OFF  the 0.531 neural rank-1 swap (arm a, cap 15) disabled (C2_CAP = 0): the uncapped swap lost 0.004.
  NEON   new cell at the end: cosmorin's public 0.532 cell (Iter17 12-architecture rank 2-25 fusion,
         cosmorin/casmi26-neon-3neural-scorers; 0.531 -> 0.532 on the same base) ported onto s6, with knobs
         NEON17_W_LOG (0.31 as published) and P9_NEON_KEEP1 (False = the 12-model fusion may also change rank 1;
         a displaced leader is hedged at rank 2). Needs one more input, pinned in the ipynb (datasetVersion 23626163,
         copied from the public 0.532 notebooks' metadata) and in REQUIRED_SOURCES of the strict pre-flight.
  DEDUP  Phase 8's cross-list rank-1 dedup cell (built and unit-tested in Phase 8, not shipped there).

Usage:
    python -m src.build_phase9_notebooks --base submission/submission_6.ipynb --meta phase8/kernels/submission_6/kernel-metadata.json \
        --neon phase9/upstream/neon17_cell_0532.py --out-dir submission --owner khangtruong1108
"""
import argparse
import base64
import copy
import hashlib
import json
import lzma
import os

from src.build_phase8_notebooks import DEDUP_CELL, PROOF_MARK, STRAT_MARK, UNLOCK_MARK, _code, _find

NEON_DATASET = 'cosmorin/casmi26-neon-3neural-scorers'
NEON_VERSION_ID = 23626163            # datasetVersion pinned by cosmorin's / mizeroluckygall's public 0.532 notebooks
NEON_SHA256 = '205b3a94ddf7088b3a5b726b8ae65658cf7ba6eeb9b43c770ef748f51cb4a2ae'
SWAP_CAP_OLD = "C2_CAP = {'a': 15, 'b': 15, 'c': 25}.get(C2_ARM, 25)"
ALL = 400

P9_UNLOCK_MARK = '# ===== ours (Phase 9): RANK-1 UNLOCK of the six-model isomer fusion (generalised) ====='
UNLOCK9_CELL = P9_UNLOCK_MARK + '''
# Phase 8 (submission_6, LB 0.535): e160 fuses the same-formula isomers of ranks 2-25 with ICEBERG, GLACIER, V10, V9,
# V7-CrossPhys and V11 but locks rank 1 (KEEP1). This cell re-runs that fusion (gl_fuse.rerank_multi, e160's member
# scores and per-branch weights, nothing re-simulated) over the whole top 25 with the scorer block scaled by
# P8_UNLOCK_W. If the fused order puts another InChIKey-14 first, it becomes rank 1 and the old leader rank 2.
# Phase 9 knobs (all False = the submission_6 behaviour):
#   P9_UNLOCK_FULL      also write the fused order of ranks 2-25 (at weight W); a displaced leader stays hedged at rank 2
#   P9_UNLOCK_XFORM     one group over the whole top 25 (cross-formula) instead of same-formula isomer groups
#   P9_UNLOCK_WEAK_POST a second pass after STRAT on the STRAT weak group (cell after STRAT)
# Skips lists with a library match >= P8_UNLOCK_LIB_GUARD and (P8_UNLOCK_SKIP_WEAK) the weak group. Commit run: dry run
# (raises on code errors). Scoring rerun: any error keeps submission.csv byte-identical.
P8_UNLOCK_W = %(w)r
P8_UNLOCK_LIB_GUARD = %(guard)r
P8_UNLOCK_SKIP_WEAK = %(skip_weak)r
P8_UNLOCK_CAP = %(cap)r
P9_UNLOCK_FULL = %(full)r
P9_UNLOCK_XFORM = %(xform)r
P9_UNLOCK_WEAK_POST = %(weak_post)r


def _p8u_run(work='/kaggle/working', g=None, only=None, tag='p8_unlock'):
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
        print(f'[{tag}] session past 8.80 h: submission.csv kept', flush=True)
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
    if P8_UNLOCK_SKIP_WEAK and only is None:
        weak = set(g['_weak_group'](work))
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    N = [S.get(n) or {} for n in ('_v10_out', '_v9_out', '_cp_out', '_v11_out')]
    st, fires, news = collections.Counter(), [], {}
    for mid, x in zip(sub.molecule_id.astype(str), sub.smiles):
        L = [t for t in x.split(';') if t]
        top = L[:25]
        if only is not None and mid not in only:
            continue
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
        if P9_UNLOCK_XFORM:
            fms = ['*'] * len(top)
        else:
            if not fl or not any(formula(s) == fl for s in top[1:]):
                st['no_isomer'] += 1
                if not P9_UNLOCK_FULL:
                    continue
            fms = [formula(s) for s in top]
        order = gl_fuse.rerank_multi(top, None, [1.0 / (i + 1) for i in range(len(top))], fms, sd,
                                     [P8_UNLOCK_W * l for l in lams], top_n=len(top), min_covered=2)
        assert sorted(order) == list(range(len(top)))
        j = order[0]
        flip = False
        if j == 0:
            st['leader_kept'] += 1
        else:
            c = top[j]
            kl, kc = key(top[0]), key(c)
            if kl is None or kc is None or kl == kc or (formula(c) != fl and not P9_UNLOCK_XFORM):
                st['same_key'] += 1
            else:
                st['eligible'] += 1
                flip = True
        if not P9_UNLOCK_FULL:
            if flip:
                fires.append((mid, top[0], top[j], j + 1))
            continue
        fused = [top[i] for i in order]
        if flip:                                    # new leader, old leader hedged at rank 2, the rest in fused order
            new = [top[j], top[0]] + [t for t in fused if t not in (top[0], top[j])]
            fires.append((mid, top[0], top[j], j + 1))
        else:                                       # leader kept, ranks 2-25 in fused order
            new = [top[0]] + [t for t in fused if t != top[0]]
        if new != top:
            news[mid] = new + L[25:]
            st['reordered'] += 1
    assert not P9_UNLOCK_FULL or P8_UNLOCK_CAP >= len(fires), 'FULL mode is uncapped'
    fires = fires[:P8_UNLOCK_CAP]
    picks = {m: (l, c) for m, l, c, _ in fires}

    def swap(m, x):
        if P9_UNLOCK_FULL:
            return ';'.join(news[m]) if m in news else x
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
    r1 = int(sum(a.split(';')[0] != b.split(';')[0] for a, b in zip(sub.smiles, res.smiles)))
    assert r1 == len(picks)
    assert changed == (len(news) if P9_UNLOCK_FULL else len(picks))
    audit = dict(w=P8_UNLOCK_W, lib_guard=P8_UNLOCK_LIB_GUARD, skip_weak=P8_UNLOCK_SKIP_WEAK, full=P9_UNLOCK_FULL,
                 xform=P9_UNLOCK_XFORM, only=None if only is None else len(only), rerun=rerun, stats=dict(st),
                 changed=changed, rank1_changed=r1, from_rank=dict(collections.Counter(r for *_, r in fires)),
                 seconds=round(time.time() - t0, 1))
    json.dump(dict(audit, fired=[dict(mid=m, lead=l, chal=c, rank=r) for m, l, c, r in fires]),
              open(os.path.join(work, f'{tag}_audit.json'), 'w'), indent=1)
    if not rerun:
        res.to_csv(os.path.join(work, f'{tag}_dryrun.csv'), index=False)
        print(f'[{tag}] commit dry run (submission.csv unchanged):', json.dumps(audit), flush=True)
        return audit
    if changed:
        sub.to_csv(os.path.join(work, f'submission_pre_{tag}.csv'), index=False)
        res.to_csv(sub_path + '.p8u_tmp', index=False)
        os.replace(sub_path + '.p8u_tmp', sub_path)
    print(f'[{tag}] applied:', json.dumps(audit), flush=True)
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

WEAK_POST_MARK = '# ===== ours (Phase 9): UNLOCK pass on the STRAT weak group ====='
WEAK_POST_CELL = WEAK_POST_MARK + '''
# STRAT gave the weak group (no library match, positive mode, external library left rank 1 alone) its pre-overlay list.
# This pass runs the same unlock (weight P8_UNLOCK_W) on those lists only, after STRAT. Commit run: dry run (the visible
# lists are library-matched, so the group is empty there). Scoring rerun: any error keeps submission.csv.
if P9_UNLOCK_WEAK_POST:
    try:
        _p9_weak = set(_weak_group())
        print(f'[p9_unlock_weak] weak group: {len(_p9_weak)} lists', flush=True)
        _p8u_run(only=_p9_weak, tag='p9_unlock_weak')
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[p9_unlock_weak] failed in the scoring rerun: submission.csv kept', flush=True)
'''

NEON_MARK = '# ===== ours (Phase 9): cosmorin 0.532 Iter17 12-architecture fusion, ported (lossless, patched knobs) ====='

# Patches applied to cosmorin's cell (each must match exactly once).
NEON_PATCHES = [
    ('NEON17_W_LOG = 0.31\n', 'NEON17_W_LOG = %(w_log)r\nP9_NEON_KEEP1 = %(keep1)r     # Phase 9: False = the 12-model fusion may change rank 1 (old leader hedged at rank 2)\n'),
    ('        keep1=True,\n    )\n', '        keep1=bool(globals().get("P9_NEON_KEEP1", True)),\n    )\n'),
    ('''        order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])
        assert int(order[0]) == 0, "KEEP1 violation!"

        reordered = [top25[i] for i in order]
        assert reordered[0] == top25[0], "KEEP1 SMILES violation!"
''', '''        if globals().get("P9_NEON_KEEP1", True):
            order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])
            assert int(order[0]) == 0, "KEEP1 violation!"
        else:                                           # Phase 9: rank 1 unlocked, displaced leader hedged at rank 2
            order = np.argsort(-sc, kind="stable")
            if int(order[0]) != 0:
                order = np.concatenate([[order[0], 0], [i for i in order[1:] if int(i) != 0]])
            assert sorted(int(i) for i in order) == list(range(K))

        reordered = [top25[i] for i in order]
        assert globals().get("P9_NEON_KEEP1", True) is False or reordered[0] == top25[0], "KEEP1 SMILES violation!"
'''),
    ('''        assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"''',
     '''        assert globals().get("P9_NEON_KEEP1", True) is False or a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"'''),
    ('''                assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"''',
     '''                assert (not P9_NEON_KEEP1) or _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"'''),
]


def neon_cell(neon_src, w_log=0.31, keep1=True):
    assert hashlib.sha256(neon_src.encode()).hexdigest() == NEON_SHA256, 'upstream 0.532 cell changed'
    src = neon_src
    for old, new in NEON_PATCHES:
        assert src.count(old) == 1, old[:80]
        src = src.replace(old, new % dict(w_log=w_log, keep1=keep1) if '%(' in new else new)
    compile(src, 'neon17', 'exec')
    body = src.encode()
    blob = base64.b85encode(lzma.compress(body, preset=9 | lzma.PRESET_EXTREME)).decode()
    return (NEON_MARK + '\n'
            f'# Patched source of cosmorin/casmi26-0531-iter17-r225-keep1 cell 39 (public LB 0.532), lzma+b85 to fit the source-size limit.\n'
            f'# Knobs: NEON17_W_LOG = {w_log!r}, P9_NEON_KEEP1 = {keep1!r}. Fails closed in the scoring rerun (as upstream).\n'
            'import base64 as _p9n_b64, lzma as _p9n_lz, hashlib as _p9n_hash\n'
            f"_p9n_body = _p9n_lz.decompress(_p9n_b64.b85decode('{blob}'))\n"
            f"assert _p9n_hash.sha256(_p9n_body).hexdigest() == '{hashlib.sha256(body).hexdigest()}'\n"
            "exec(compile(_p9n_body.decode('utf-8'), 'neon17_12arch_fdb_p9.py', 'exec'), globals())\n")


def _replace_unlock(nb, u):
    i = _find(nb, UNLOCK_MARK)
    src = UNLOCK9_CELL % u
    compile(src, 'p9-unlock', 'exec')
    nb['cells'][i] = _code(src, 'p9-unlock')


def build(base, neon_src, unlock=None, swap_off=False, neon=None, dedup=False, note=''):
    """base: submission_6 (0.535). unlock: overrides of the unlock knobs; neon: None or dict(w_log, keep1)."""
    nb = copy.deepcopy(base)
    u = dict(w=3.0, guard=0.825, skip_weak=True, cap=ALL, full=False, xform=False, weak_post=False)
    u.update(unlock or {})
    _replace_unlock(nb, u)
    if u['weak_post']:
        nb['cells'].insert(_find(nb, STRAT_MARK) + 1, _code(WEAK_POST_CELL, 'p9-unlock-weak'))
    if swap_off:
        from src.build_phase6_variants import swap_index
        i = swap_index(nb)
        s = ''.join(nb['cells'][i]['source'])
        assert s.count(SWAP_CAP_OLD) == 1
        s = s.replace(SWAP_CAP_OLD, "C2_CAP = 0   # Phase 9: swap off (the uncapped swap lost 0.004; cap 0 = no fire, list kept)")
        compile(s, 'swap', 'exec')
        nb['cells'][i]['source'] = s.splitlines(keepends=True)
    if dedup:
        nb['cells'].insert(_find(nb, PROOF_MARK), _code(DEDUP_CELL, 'p8-dedup'))
    if neon is not None:
        nb['cells'].insert(_find(nb, PROOF_MARK), _code(neon_cell(neon_src, **neon), 'p9-neon17'))
        pf = _find(nb, '# ── Phase 7 pre-flight (STRICT)')
        s = ''.join(nb['cells'][pf]['source'])
        old = "'metric/rdkit-2026-3-3-wheel', "
        assert s.count(old) == 1
        s = s.replace(old, old + f"'{NEON_DATASET}', ")
        compile(s, 'preflight', 'exec')
        nb['cells'][pf]['source'] = s.splitlines(keepends=True)
        ds = nb['metadata']['kaggle']['dataSources']
        assert NEON_VERSION_ID not in [d['sourceId'] for d in ds]
        k = next(i for i, d in enumerate(ds) if d['sourceType'] == 'kernelVersion')
        ds.insert(k, {'sourceType': 'datasetVersion', 'sourceId': NEON_VERSION_ID})
    # drop the Phase 8 hand-off note; the Phase 9 note goes on top
    if nb['cells'][0]['cell_type'] == 'markdown' and ''.join(nb['cells'][0]['source']).startswith('## Phase 8 hand-off'):
        nb['cells'].pop(0)
    if note:
        nb['cells'].insert(0, dict(cell_type='markdown', id='p9-note', metadata={}, source=note.splitlines(keepends=True)))
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    return nb


NOTE = """## Phase 9 hand-off notebook: `{name}`
Base: our **submission_6** (public LB **0.535**: the 0.531 notebook + rank-1 UNLOCK of the six-model isomer fusion at
scorer weight 3.0), with pinned inputs and the strict pre-flight. Change: {change}

All changes sit after the six-model fusion and fail closed in the scoring rerun (any error keeps the previous list).
**Attach all inputs: the first code cell raises if one is missing.**{neon}
"""
NEON_NOTE = (f"\n\nThis notebook needs one input more than submission_6: `{NEON_DATASET}` (pinned in the notebook metadata, "
             "the version used by the public 0.532 notebooks).")

# name, slug, title, build kwargs, change text
VARIANTS = [
    ('submission_13', 'casmi26-p9-s13-unlock60', 'CASMI26 P9 s13 unlock60',
     dict(unlock=dict(w=6.0)),
     'UNLOCK weight 3.0 -> **6.0** (a 2-isomer group flips at > 58 % weighted scorer agreement instead of > 67 %).'),
    ('submission_14', 'casmi26-p9-s14-unlock-inf', 'CASMI26 P9 s14 unlock inf',
     dict(unlock=dict(w=1000.0)),
     'UNLOCK weight 3.0 -> **1000** (the six scorers alone decide rank 1 within the isomer group; the rank prior only breaks ties).'),
    ('submission_15', 'casmi26-p9-s15-unlock30-full', 'CASMI26 P9 s15 unlock30 full',
     dict(unlock=dict(full=True)),
     'UNLOCK 3.0 writes the **whole fused order** of every same-formula group (ranks 2-25 too), not only the rank-1 swap; a displaced leader stays at rank 2.'),
    ('submission_16', 'casmi26-p9-s16-unlock30-g95', 'CASMI26 P9 s16 unlock30 guard95',
     dict(unlock=dict(guard=0.95)),
     'UNLOCK 3.0 with the library guard raised 0.825 -> **0.95** (moderately library-matched lists are unlocked too).'),
    ('submission_17', 'casmi26-p9-s17-unlock30-weakpost', 'CASMI26 P9 s17 unlock30 weak post',
     dict(unlock=dict(weak_post=True)),
     'UNLOCK 3.0 also on the **STRAT weak group**, as a second pass after STRAT (STRAT itself unchanged).'),
    ('submission_18', 'casmi26-p9-s18-unlock30-xform', 'CASMI26 P9 s18 unlock30 xform',
     dict(unlock=dict(xform=True)),
     'UNLOCK 3.0 **across formulas**: the whole top 25 is one group (ICE/GL cover only isomers; the 4 neural scorers cover all).'),
    ('submission_19', 'casmi26-p9-s19-unlock30-noswap', 'CASMI26 P9 s19 unlock30 no swap',
     dict(swap_off=True),
     'the 0.531 neural rank-1 swap (arm a, cap 15) **switched off** (uncapped it lost 0.004; the unlock now covers rank 1).'),
    ('submission_20', 'casmi26-p9-s20-unlock60-full-g95-weak', 'CASMI26 P9 s20 unlock all in',
     dict(unlock=dict(w=6.0, full=True, guard=0.95, weak_post=True)),
     '**UNLOCK all in**: weight 6.0, whole fused order, library guard 0.95, weak-group pass after STRAT.'),
    ('submission_21', 'casmi26-p9-s21-neon', 'CASMI26 P9 s21 neon',
     dict(neon=dict(w_log=0.31, keep1=True)),
     "+ **cosmorin's 0.532 12-model rank 2-25 fusion** (NEON17, as published: w_log 0.31, rank 1 locked) at the end."),
    ('submission_22', 'casmi26-p9-s22-neon-w62', 'CASMI26 P9 s22 neon w62',
     dict(neon=dict(w_log=0.62, keep1=True)),
     '+ NEON17 12-model rank 2-25 fusion at **double weight** (w_log 0.62), rank 1 locked.'),
    ('submission_23', 'casmi26-p9-s23-neon-r1', 'CASMI26 P9 s23 neon r1',
     dict(neon=dict(w_log=0.31, keep1=False)),
     '+ NEON17 with **rank 1 unlocked** (w_log 0.31: the 12-model signal must beat log 2 at rank 2; old leader hedged at rank 2).'),
    ('submission_24', 'casmi26-p9-s24-neon-r1-w62', 'CASMI26 P9 s24 neon r1 w62',
     dict(neon=dict(w_log=0.62, keep1=False)),
     '+ NEON17 with **rank 1 unlocked at double weight** (w_log 0.62).'),
    ('submission_25', 'casmi26-p9-s25-unlock60-neon', 'CASMI26 P9 s25 unlock60 neon',
     dict(unlock=dict(w=6.0), neon=dict(w_log=0.31, keep1=True)),
     'submission_13 (UNLOCK 6.0) + submission_21 (NEON17 as published): the two most likely gains together.'),
    ('submission_26', 'casmi26-p9-s26-neon-dedup', 'CASMI26 P9 s26 neon dedup',
     dict(neon=dict(w_log=0.31, keep1=True), dedup=True),
     'submission_21 + Phase 8 **cross-list rank-1 DEDUP** (lists sharing a rank-1 InChIKey-14 keep it only where it is strongest).'),
    ('submission_27', 'casmi26-p9-s27-unlock-inf-full-noswap', 'CASMI26 P9 s27 unlock inf full noswap',
     dict(unlock=dict(w=1000.0, full=True), swap_off=True),
     'the six-model fusion alone orders every isomer group: UNLOCK weight 1000, whole fused order, neural swap off.'),
    ('submission_28', 'casmi26-p9-s28-all-in', 'CASMI26 P9 s28 all in',
     dict(unlock=dict(w=6.0, full=True, guard=0.95, weak_post=True), neon=dict(w_log=0.62, keep1=False), dedup=True),
     '**everything bold at once**: submission_20 (UNLOCK all in) + NEON17 rank 1 unlocked at w_log 0.62 + DEDUP.'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='submission/submission_6.ipynb (LB 0.535)')
    ap.add_argument('--meta', required=True, help='kernel-metadata.json of submission_6')
    ap.add_argument('--neon', required=True, help='phase9/upstream/neon17_cell_0532.py')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--owner', required=True)
    ap.add_argument('--kernels-dir', default='phase9/kernels')
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    base = json.load(open(a.base))
    neon_src = open(a.neon).read()
    meta0 = json.load(open(a.meta))
    os.makedirs(a.out_dir, exist_ok=True)
    for name, slug, title, kw, change in VARIANTS:
        if a.only and name not in a.only:
            continue
        nb = build(base, neon_src, note=NOTE.format(name=name, change=change, neon=NEON_NOTE if kw.get('neon') else ''), **kw)
        txt = json.dumps(nb, indent=1, ensure_ascii=False)
        assert len(txt.encode()) < 1_000_000, f'{name}: {len(txt.encode())} B'
        fn = name + '.ipynb'
        open(os.path.join(a.out_dir, fn), 'w').write(txt)
        d = os.path.join(a.kernels_dir, name)
        os.makedirs(d, exist_ok=True)
        meta = {k: meta0[k] for k in ('language', 'kernel_type', 'enable_gpu', 'enable_tpu', 'enable_internet',
                                      'kernel_sources', 'competition_sources', 'model_sources', 'machine_shape') if k in meta0}
        ds = list(meta0['dataset_sources'])
        if kw.get('neon'):
            ds.insert(ds.index('metric/rdkit-2026-3-3-wheel'), NEON_DATASET)
        meta.update(id=f'{a.owner}/{slug}', title=title, code_file=fn, is_private=True, keywords=[], dataset_sources=ds)
        json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
        print(f'{name}: {kw} size={len(txt.encode())} B')


if __name__ == '__main__':
    main()
