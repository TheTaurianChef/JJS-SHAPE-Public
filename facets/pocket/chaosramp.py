"""Jason: weight the prime wheels by the chaos in the gaps (GUE ramp, Heisenberg time log(T/2pi)) and track the height."""
import numpy as np, json
from math import pi
z = np.load('data/zeros1500.npy'); z = z[z > 20]
rng = np.random.default_rng(3)
def primes(n):
    s = np.ones(n+1, bool); s[:2] = 0
    for i in range(2, int(n**.5)+1):
        if s[i]: s[i*i::i] = 0
    return np.nonzero(s)[0].astype(float)
P = primes(2_000_000); LP = np.log(P)
def auc(a, b):
    allv = np.concatenate([a, b]); r = allv.argsort().argsort()[:len(a)] + 1
    return 1 - (r.sum() - len(a)*(len(a)+1)/2) / (len(a)*len(b))
def fixed(t, N=1000):
    m = P <= N; return (LP[m]*P[m]**-.5*np.cos(np.outer(t, LP[m]))).sum(1)
def ramp(t, k):
    out = np.empty(len(t))
    for i, tt in enumerate(t):
        L = k*np.log(tt/(2*pi)); m = LP < L
        w = P[m]**-.5*LP[m]*(1 - LP[m]/L); out[i] = (w*np.cos(tt*LP[m])).sum()
    return out
def hard(t, k):  # same primes as the ramp, no taper: is it the taper or just the growing cutoff?
    out = np.empty(len(t))
    for i, tt in enumerate(t):
        L = k*np.log(tt/(2*pi)); m = LP < L
        out[i] = (P[m]**-.5*LP[m]*np.cos(tt*LP[m])).sum()
    return out
wins = [(20, 500), (500, 1000), (1000, 1500), (1500, 1981)]
res = []
for lo, hi in wins:
    zz = z[(z >= lo) & (z < hi)]; TT = rng.uniform(lo, hi, 4000)
    row = dict(window=f'{lo}-{hi}', zeros=len(zz), primes_k1=int((LP < np.log(hi/(2*pi))).sum()),
               fixed1000=auc(fixed(zz), fixed(TT)))
    for k in (1, 2, 4):
        row[f'ramp_k{k}'] = auc(ramp(zz, k), ramp(TT, k)); row[f'hard_k{k}'] = auc(hard(zz, k), hard(TT, k))
    res.append(row); print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in row.items()})
json.dump(res, open('experiments/chaosramp.json', 'w'), indent=1)
