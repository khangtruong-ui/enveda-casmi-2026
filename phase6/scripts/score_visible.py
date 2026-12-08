"""Score submission CSVs against the visible-test truth from recover_visible_truth.py (MRR@25, raw InChIKey-14).
Usage (from a dir holding comp/visible_truth.csv): python score_visible.py a.csv b.csv
Note: production pools exclude train structures, so final lists cannot be scored meaningfully on the visible set.
"""
import sys, pandas as pd
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
truth=pd.read_csv('comp/visible_truth.csv').set_index('molecule_id').ik14.to_dict()
def k(s):
    m=Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m else None
for f in sys.argv[1:]:
    s=pd.read_csv(f,dtype=str,keep_default_na=False)
    rr=[]; 
    for m,x in zip(s.molecule_id,s.iloc[:,1]):
        L=[t for t in x.split(';') if t]
        if len(L)<2: continue
        ks=[k(t) for t in L[:25]]; r=next((i+1 for i,q in enumerate(ks) if q==truth[m]),None); rr.append((m,r))
    mrr=sum(1/r for _,r in rr if r)/max(len(rr),1)
    print(f, 'n',len(rr),'MRR',round(mrr,4),'ranks',[r for _,r in rr])
