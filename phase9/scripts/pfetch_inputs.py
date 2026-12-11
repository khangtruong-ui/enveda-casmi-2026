# Usage: python phase9/scripts/pfetch_inputs.py <kernel-metadata.json> [workers=4]; then python phase6/scripts/fix_input_layout.py --fix <datasets...>
# Parallel Kaggle input mirror: whole small datasets, per-file big ones; 3 workers, paced, with backoff.
import json, os, sys, time, zipfile, threading, subprocess, random
from concurrent.futures import ThreadPoolExecutor
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
meta = json.load(open(sys.argv[1])); W = int(sys.argv[2]) if len(sys.argv) > 2 else 3
ROOT = '/kaggle/input'; os.makedirs(ROOT, exist_ok=True); os.makedirs('/kaggle/working', exist_ok=True)
lock = threading.Lock()
def log(*a):
    with lock: print(time.strftime('%H:%M:%S'), *a, flush=True)
def run(cmd):
    for att in range(8):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0: return True
        time.sleep(min(60, 3 * 2 ** att) + random.random())
    log('FAIL', ' '.join(cmd), r.stderr[-200:]); return False
def listf(d):
    fs, tok = [], None
    while True:
        r = api.dataset_list_files(d, page_token=tok, page_size=200); fs += r.files
        tok = getattr(r, 'next_page_token', None)
        if not tok: break
    return fs
jobs = []
C = 'enveda-CASMI26-molecule-id-mass-spectra'
for f in ['sample_submission.csv', 'test.parquet', 'train.parquet']:
    jobs.append(('comp', C, f))
for d in meta['dataset_sources']:
    fs = listf(d); size = sum(int(f.total_bytes or 0) for f in fs)
    if size > 2e9:
        for f in sorted(fs, key=lambda f: -int(f.total_bytes or 0)): jobs.append(('file', d, f.name))
    else: jobs.append(('whole', d, None))
for k in meta.get('kernel_sources', []): jobs.append(('kernel', k, None))
log('jobs', len(jobs))
def unz(dirp):
    for z in [x for x in os.listdir(dirp) if x.endswith('.zip')]:
        p = os.path.join(dirp, z)
        try:
            with zipfile.ZipFile(p) as zf: zf.extractall(dirp)
            os.remove(p)
        except zipfile.BadZipFile: pass
def do(j):
    kind, d, f = j; time.sleep(1.5)
    if kind == 'comp':
        dirp = f'{ROOT}/{C}'; os.makedirs(dirp, exist_ok=True)
        if os.path.exists(f'{dirp}/{f}'): return
        run(['kaggle', 'competitions', 'download', C, '-f', f, '-p', dirp, '-q']); unz(dirp)
    elif kind == 'whole':
        slug = d.split('/')[1]; dirp = f'{ROOT}/{slug}'
        if os.path.isdir(dirp) and os.listdir(dirp): return
        os.makedirs(dirp, exist_ok=True)
        if not run(['kaggle', 'datasets', 'download', d, '-p', dirp, '--unzip', '-q']):
            for x in listf(d): do(('file', d, x.name))
    elif kind == 'file':
        slug = d.split('/')[1]; dst = f'{ROOT}/{slug}/{f}'
        if os.path.exists(dst): return
        dirp = os.path.dirname(dst); os.makedirs(dirp, exist_ok=True)
        if run(['kaggle', 'datasets', 'download', d, '-f', f, '-p', dirp, '-q']): unz(dirp)
    elif kind == 'kernel':
        s = d.split('/')[1]; dirp = f'{ROOT}/{s}'; os.makedirs(dirp, exist_ok=True)
        run(['kaggle', 'kernels', 'output', d, '-p', dirp])
    log('done', kind, d, f or '')
with ThreadPoolExecutor(W) as ex: list(ex.map(do, jobs))
log('FETCH_DONE')
