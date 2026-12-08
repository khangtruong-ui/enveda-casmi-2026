"""Win/loss of each neural rank-1 swap against the visible-test truth (diagnostic only).

For every arm directory written by run_local.py (arm_<name>/c2*_real_audit.json), each fired swap is scored:
  win  = the challenger (new rank 1) is the true structure (inchikey14)
  loss = the demoted leader (old rank 1) was the true structure
Fires are listed in margin order (the order the cap cuts), so cumulative wins/losses at cap k read off directly.

CAVEAT: the visible molecules are enveda-180 TRAIN spectra and the four neural scorers were trained on train.parquet,
so their agreement is optimistic here; these molecules are also library-matched, so the swap only fires with the
library guard opened (C2_LIB_GUARD=None). Treat as an upper bound / sanity check, never as an LB estimate.
Usage: python -I phase6/scripts/visible_swap_precision.py <visible_truth.csv> <out.json> <arm_dir> [<arm_dir> ...]
"""
import glob
import json
import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def ik14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m else None


def main(truth_csv, out, *arm_dirs):
    truth = pd.read_csv(truth_csv, dtype=str).set_index('molecule_id').ik14.to_dict()
    res = {}
    for d in arm_dirs:
        for f in sorted(glob.glob(os.path.join(d, 'c2*_real_audit.json'))):
            a = json.load(open(f))
            rows = []
            for e in a.get('fired', []):
                t = truth.get(str(e['mid']))
                rows.append(dict(mid=e['mid'], branch=e['branch'], chal_rank=e['rank'], metric=e['metric'],
                                 win=ik14(e['chal']) == t, loss=ik14(e['lead']) == t))
            by = {}
            for br in sorted({r['branch'] for r in rows}):
                rr = [r for r in rows if r['branch'] == br]
                by[br] = dict(fired=len(rr), wins=sum(r['win'] for r in rr), losses=sum(r['loss'] for r in rr),
                              cum_wins=list(pd.Series([r['win'] for r in rr]).cumsum().astype(int)),
                              cum_losses=list(pd.Series([r['loss'] for r in rr]).cumsum().astype(int)))
            res[os.path.basename(d.rstrip('/'))] = dict(lib_guard=a.get('lib_guard'), stats=a.get('stats'), by_branch=by,
                                                        changed=a.get('changed'), reason=a.get('reason'))
            print(os.path.basename(d.rstrip('/')), {b: (v['fired'], v['wins'], v['losses']) for b, v in by.items()},
                  'changed', a.get('changed'), a.get('reason'))
    json.dump(res, open(out, 'w'), indent=1, default=int)


if __name__ == '__main__':
    main(*sys.argv[1:])
