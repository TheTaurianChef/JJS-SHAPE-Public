"""Jason: keep prime wheels turning at t*log p, weight each prime by p^3+1. How well does the sum find the zeros?"""
import numpy as np, json
z = np.load('data/zeros1500.npy'); z = z[z > 20]
rng = np.random.default_rng(2); T = rng.uniform(z.min(), z.max(), 20000)
def primes(n):
    s = np.ones(n+1, bool); s[:2] = 0
    for i in range(2, int(n**.5)+1):
        if s[i]: s[i*i::i] = 0
    return np.nonzero(s)[0].astype(float)
def auc(a, b):  # chance a random zero value is BELOW a random-height value
    allv = np.concatenate([a, b]); r = allv.argsort().argsort()[:len(a)] + 1
    return 1 - (r.sum() - len(a)*(len(a)+1)/2) / (len(a)*len(b))
def S(t, p, w): return (w[None, :]*np.cos(np.log(p)[None, :]*t[:, None])).sum(1)
out = []
for N in (100, 1000):
    p = primes(N); base = p**-0.5
    ws = {'plain p^-1/2': base,
          'log(p^3+1) p^-1/2': np.log(p**3+1)*base,
          '(p^3+1)/p^3 p^-1/2': (p**3+1)/p**3*base,
          'raw (p^3+1) p^-1/2': (p**3+1)*base,
          'log p p^-1/2 (von Mangoldt, known)': np.log(p)*base,
          'random weights, same spread as log(p^3+1)': rng.permutation(np.log(p**3+1))*base}
    for k, w in ws.items():
        a, b = S(z, p, w), S(T, p, w)
        out.append(dict(N=N, weight=k, AUC=auc(a, b), z_dip=(a.mean()-b.mean())/(b.std()/np.sqrt(len(a)))))
for o in out: print(o['N'], f"{o['weight']:45s} AUC={o['AUC']:.3f}  z={o['z_dip']:.1f}")
json.dump(out, open('experiments/hermweights.json', 'w'), indent=1, default=float)
