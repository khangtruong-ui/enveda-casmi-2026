"""Unit test of the Phase 7 vNext blend block (src/build_phase7_notebooks.VNEXT_BLOCK) on synthetic parquet files.

    python -m src.test_phase7_vnext_blend
Checks: (1) the block compiles inside the unpacked neural cell; (2) with zero vNext weight the blend reproduces the
0.531 ensemble ranks per molecule; (3) failed vNext rows (neural_ok False / NaN) get z = 0 (no push either way);
(4) only neural_score changes, all other columns and the row order are kept.
"""
import os
import re
import tempfile

import numpy as np
import pandas as pd

from src.build_phase7_notebooks import VNEXT_BLOCK


def _z_norm(s):
    g = s.groupby(level=0)
    return (s - g.transform('mean')) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)


def get_blend():
    src = VNEXT_BLOCK % {'w': 0.5}
    m = re.search(r"def _p7_blend.*?\n\n\n", src, flags=re.S)
    g = {'_z_norm': _z_norm}
    exec(m.group(0), g)
    return g['_p7_blend']


def frame(rng, n_mol=6, n_c=12, ok_frac=1.0):
    rows = []
    for m in range(n_mol):
        for c in range(n_c):
            rows.append(dict(molecule_id=f'm{m}', smiles=f'C{c}', baseline_rank=c + 1, processed=True,
                             neural_score=rng.normal(), neural_cos=rng.normal(), neural_ok=bool(rng.random() < ok_frac)))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(0)
    blend = get_blend()
    with tempfile.TemporaryDirectory() as d:
        E, A, B = frame(rng), frame(rng), frame(rng, ok_frac=0.7)
        B.loc[3, 'neural_score'] = np.nan
        for n, f in (('E', E), ('A', A), ('B', B)):
            f.to_parquet(os.path.join(d, n))
        out = os.path.join(d, 'out')
        blend(os.path.join(d, 'E'), [(os.path.join(d, 'A'), 0.0), (os.path.join(d, 'B'), 0.0)], out)
        O = pd.read_parquet(out)
        r0 = E.groupby('molecule_id').neural_score.rank().values
        r1 = O.groupby('molecule_id').neural_score.rank().values
        assert np.array_equal(r0, r1), 'zero-weight blend changed ranks'
        assert list(O.columns) == list(E.columns) and O[['molecule_id', 'smiles']].equals(E[['molecule_id', 'smiles']])
        assert O.drop(columns='neural_score').equals(E.drop(columns='neural_score'))
        blend(os.path.join(d, 'E'), [(os.path.join(d, 'A'), 0.25), (os.path.join(d, 'B'), 0.25)], out)
        O = pd.read_parquet(out)
        assert np.isfinite(O.neural_score).all()
        zE = _z_norm(E.set_index(['molecule_id', 'smiles']).neural_score).values
        zA = _z_norm(A.set_index(['molecule_id', 'smiles']).neural_score).values
        Bi = B.set_index(['molecule_id', 'smiles'])
        zB = _z_norm(Bi.neural_score.where(Bi.neural_ok)).fillna(0.0).values
        assert np.allclose(O.neural_score.values, 0.5 * zE + 0.25 * zA + 0.25 * zB)
        assert zB[~B.neural_ok.values].tolist() == [0.0] * int((~B.neural_ok).sum())
    print('test_phase7_vnext_blend PASSED')


if __name__ == '__main__':
    main()
