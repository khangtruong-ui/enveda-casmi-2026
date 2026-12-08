"""Repair the layout of datasets mirrored file by file into /kaggle/input/<slug>.

Kaggle CLI 2.x `datasets download -f <dir/file> -p <dir>` sometimes nests the file one level too deep
(e.g. <slug>/casmi26-v4b-models/casmi26-v4b-models/MANIFEST.json), and the v4g notebook stage then fails
"dataset files differ from MANIFEST.json". This script moves every listed file to <slug>/<listed path>,
matching by basename + size and preferring candidates whose path shares the listed directories.
It deletes leftover *.zip / *.kaggle-partial files and empty directories.
Usage: python phase6/scripts/fix_input_layout.py [--fix] owner/slug [owner/slug ...]   (no --fix = report)
"""
import os, sys, shutil
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi(); api.authenticate()
fix = '--fix' in sys.argv
for d in [a for a in sys.argv[1:] if a!='--fix']:
    slug=d.split('/')[1]; root=f'/kaggle/input/{slug}'
    fs,tok=[],None
    while True:
        r=api.dataset_list_files(d,page_token=tok,page_size=200); fs+=r.files; tok=getattr(r,'next_page_token',None)
        if not tok: break
    want={f.name:int(f.total_bytes or 0) for f in fs}
    have={}
    for dp,_,fn in os.walk(root):
        for x in fn: have.setdefault(x,[]).append(os.path.join(dp,x))
    miss=[n for n in want if not os.path.exists(os.path.join(root,n))]
    moved=unres=0
    for n in miss:
        c=[p for p in have.get(os.path.basename(n),[]) if os.path.exists(p) and (os.path.getsize(p)==want[n] or want[n]==0)
           and os.path.relpath(p,root) not in want]
        parts=os.path.dirname(n).split('/')
        c.sort(key=lambda p: -sum(x in p.split('/') for x in parts))
        if len(c)>=1 and fix:
            dst=os.path.join(root,n); os.makedirs(os.path.dirname(dst),exist_ok=True); shutil.move(c[0],dst); have[os.path.basename(n)].remove(c[0]); moved+=1
        elif not c: unres+=1; print('  unresolved',n)
    if fix:
        for dp,_,fn in os.walk(root):
            for x in fn:
                if x.endswith(('.zip','.kaggle-partial')): os.remove(os.path.join(dp,x))
        for dp,_,_ in sorted(os.walk(root),key=lambda t:-len(t[0])):
            if not os.listdir(dp): os.rmdir(dp)
    print(d,'files',len(want),'missing',len(miss),'moved',moved,'unresolved',unres)
