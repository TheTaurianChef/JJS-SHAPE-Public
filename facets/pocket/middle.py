"""Middle ground (Jason): how many primes are needed, as a function of height, to hold a fixed zero-detection score?"""
import numpy as np, json
from math import pi
z = np.load('data/zeros1500.npy'); z = z[z > 20]
rng = np.random.default_rng(4)
def primes(n):
    s = np.ones(n+1, bool); s[:2] = 0
    for i in range(2, int(n**.5)+1):
        if s[i]: s[i*i::i] = 0
    return np.nonzero(s)[0].astype(float)
P = primes(1_000_000); LP = np.log(P); W = LP*P**-.5
grid = np.unique(np.round(np.logspace(np.log10(5), 6, 40)))
cut = np.searchsorted(P, grid, side='right')
def auc(a, b):
    allv = np.concatenate([a, b]); r = allv.argsort().argsort()[:len(a)] + 1
    return 1 - (r.sum() - len(a)*(len(a)+1)/2) / (len(a)*len(b))
def partial_sums(t):  # rows: heights, cols: cutoffs in grid
    out = np.zeros((len(t), len(grid))); acc = np.zeros(len(t)); prev = 0
    for j, c in enumerate(cut):
        for s in range(prev, c, 4000):
            e = min(c, s+4000); acc += (W[s:e]*np.cos(np.outer(t, LP[s:e]))).sum(1)
        prev = c; out[:, j] = acc
    return out
wins = [(20, 300), (300, 600), (600, 900), (900, 1200), (1200, 1600), (1600, 1981)]
res = []
for lo, hi in wins:
    zz = z[(z >= lo) & (z < hi)]; TT = rng.uniform(lo, hi, 3000)
    A, B = partial_sums(zz), partial_sums(TT)
    aucs = [auc(A[:, j], B[:, j]) for j in range(len(grid))]
    row = dict(window=(lo, hi), Tmid=float(np.median(zz)), aucs=aucs, best=max(aucs), bestX=float(grid[int(np.argmax(aucs))]))
    for tgt in (0.85, 0.90, 0.93):
        ok = [g for g, a in zip(grid, aucs) if a >= tgt]; row[f'X_{tgt}'] = float(ok[0]) if ok else None
    res.append(row)
    print(row['window'], 'best', round(row['best'], 3), 'at X=', row['bestX'], {k: row[k] for k in row if k.startswith('X_')})
for tgt in (0.85, 0.90, 0.93):
    pts = [(r['Tmid']/(2*pi), r[f'X_{tgt}']) for r in res if r[f'X_{tgt}']]
    if len(pts) >= 3:
        a = np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0]
        print(f'target {tgt}: X grows like (T/2pi)^{a:.2f}')
json.dump(dict(grid=grid.tolist(), rows=res), open('experiments/middle.json', 'w'), indent=1)
