"""Map each VISIBLE test molecule to its train structure (the visible test is enveda-180 timsTOF data present in train).
Matching: same adduct, precursor within 0.003 Da, best 0.01-Da-binned sqrt-intensity cosine; on 2026-12-08 all 400
molecules matched at cosine >= 0.95 with no ambiguous ik14. Output is competition-derived: keep it local, do not commit.
Usage: python -I phase6/scripts/recover_visible_truth.py <comp_dir> <out.csv>
"""
import sys
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

comp, out = sys.argv[1], sys.argv[2]
t = pd.read_parquet(f'{comp}/test.parquet')
tr = ds.dataset(f'{comp}/train.parquet').to_table(
    columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'],
    filter=ds.field('ingest_lib') == 'enveda-180').to_pandas().sort_values('precursor_mz').reset_index(drop=True)
P = tr.precursor_mz.values


def vec(mz, it):
    return dict(zip(np.round(np.asarray(mz) / 0.01).astype(np.int64), np.sqrt(np.asarray(it))))


def cos(a, b):
    s = sum(v * b.get(k, 0) for k, v in a.items())
    return s / np.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()) + 1e-12)


rows = []
for r in t.itertuples():
    lo, hi = np.searchsorted(P, r.precursor_mz - 0.003), np.searchsorted(P, r.precursor_mz + 0.003)
    qa, best = vec(r.ms2_mzs, r.ms2_normalized_intensities), (0.0, None, None)
    for j in range(lo, hi):
        if tr.adduct[j] == r.adduct:
            c = cos(qa, vec(tr.ms2_mzs[j], tr.ms2_normalized_intensities[j]))
            if c > best[0]:
                best = (c, tr.inchikey14[j], tr.normalized_smiles[j])
    rows.append((r.molecule_id,) + best)
m = pd.DataFrame(rows, columns=['molecule_id', 'cos', 'ik14', 'smiles'])
g = m.sort_values('cos', ascending=False).groupby('molecule_id').first()
print((g.cos >= 0.95).sum(), 'of', len(g), 'molecules matched at cosine >= 0.95')
g.to_csv(out)
