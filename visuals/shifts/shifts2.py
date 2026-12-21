# Fairness check: my first aurora mapping put its lowest line exactly at log 2 (the strongest prime wave). Redo with
# 300 random stretches/shifts of the aurora's log-energies, and 300 random 13-frequency sets, same fit/test split.
import numpy as np, json
exec(open('shifts.py').read().split("res = {'prime'")[0])
lam = np.array([337.1, 357.7, 380.5, 391.4, 427.8, 470.9, 486.1, 557.7, 630.0, 636.4, 656.3, 777.4, 844.6])
L = np.log(1239.84/lam); L = (L - L.min())/(L.max() - L.min())        # aurora pattern on [0,1]
def design(fr): return np.hstack([np.sin(np.outer(Z, fr)), np.cos(np.outer(Z, fr))])
tr, te = slice(0, 750), slice(750, K)
def score(fr):
    A = design(fr); c, *_ = np.linalg.lstsq(A[tr], d[tr], rcond=None); return np.corrcoef(A[te]@c, d[te])[0, 1]
rng = np.random.default_rng(11)
lo, hi = np.log(2), np.log(41)          # same window the first 13 primes occupy
au, rn = [], []
for _ in range(300):
    w = rng.uniform(0.3, 1.0)*(hi-lo); a = rng.uniform(lo, hi-w)
    au.append(score(a + w*L)); rn.append(score(np.sort(rng.uniform(lo, hi, 13))))
au, rn = np.array(au), np.array(rn)
p13 = score(np.log(primes(41)[:13].astype(float)))
print(f'13 primes: {p13:.3f}')
print(f'aurora pattern, 300 placements: median {np.median(au):.3f}, 90% {np.quantile(au,.9):.3f}, max {au.max():.3f}')
print(f'random 13 frequencies, 300 sets: median {np.median(rn):.3f}, 90% {np.quantile(rn,.9):.3f}, max {rn.max():.3f}')
print(f'share of aurora placements beating random median: {np.mean(au > np.median(rn)):.2f}')
json.dump(dict(p13=float(p13), au=au.round(4).tolist(), rn=rn.round(4).tolist()), open('shifts2.json', 'w'))
