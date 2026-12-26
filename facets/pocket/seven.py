"""Why does 7 lock the first zero? Run the ACLG window ground state (facets/aclg/hpN.py) for chosen prime sets and windows,
collect zero errors and the ground eigenvalue. Usage: python3 experiments/seven.py  (runs everything, 2 at a time)."""
import subprocess, json, os, itertools
from concurrent.futures import ThreadPoolExecutor
SETS29 = ['', '2', '2,3', '2,3,5', '2,3,5,7', '7', '2,7', '3,7', '5,7', '2,3,7', '2,5,7', '3,5,7', '2,3,5,11', '2,3,5,13',
          '2,3,11', '2,3,5,7,11', None]
OTHER = ['2,3,5', '2,3,5,7', '2,3,5,11', '2,3,7', None]
EXTRA = [(13, 66, '2,3'), (13, 66, '2'), (13, 66, '2,3,11'), (53, 146, '2,3,5,7,11'), (53, 146, '2,3,5,7,11,13'), (53, 146, '2,3,5,7,11,13,17'), (53, 146, '2,3,5,7,11,13,17,19,23'), (53, 146, '2,3,5,7,11,13,17,19,23,29,31'), (29, 98, '2,3,5,7,13'), (29, 98, '3,5,7,11'), (29, 98, '2,5,7,11')]
jobs = [(29, 98, s) for s in SETS29] + [(l2, int(2*l2+40), s) for l2 in (13, 53) for s in OTHER
                                        if not (l2 == 13 and s and '13' in s)] + EXTRA
def run(job):
    l2, N, keep = job
    env = dict(os.environ); suf = ''
    if keep is not None: env['KEEP'] = keep; suf = '_K' + (keep.replace(',', '-') or 'none')
    f = f'facets/aclg/hp_{l2}_N{N}{suf}.json'
    if not os.path.exists(f) or 'hp_err' not in json.load(open(f)):
        subprocess.run(['python3', 'hpN.py', str(l2), '400', str(N)], cwd='facets/aclg', env=env, capture_output=True)
    d = json.load(open(f))
    return dict(l2=l2, keep='all' if keep is None else (keep or 'none'), lam=float(d['lam']),
                err=[float(x) for x in d['hp_err'][:5]])
with ThreadPoolExecutor(2) as ex: res = list(ex.map(run, jobs))
for r in res:
    lock = r['err'][0] < 1e-6
    print(f"l2={r['l2']:3d} {r['keep']:14s} lam={r['lam']:10.2e} zero1 {r['err'][0]:.1e}  zeros1-5 " +
          ' '.join(f'{e:.0e}' for e in r['err']) + ('  LOCKED' if lock else ''))
json.dump(res, open('experiments/seven.json', 'w'), indent=1)
