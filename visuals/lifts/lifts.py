import numpy as np, json, math
# (1) toy balance
X = np.logspace(4, 16, 13)
def best(Xv, cost):
    ks = np.unique(np.logspace(0, 9, 4000).astype(np.int64)); E = Xv/ks + cost(ks); i = np.argmin(E); return ks[i], E[i]
sched = {'lifts only (cost k)': lambda k: k.astype(float),
         'paired, cost k^0.75': lambda k: k**0.75, 'paired, cost k^0.5': lambda k: k**0.5,
         'paired, geometric shrink 0.99': lambda k: (1 - 0.99**k)/(1 - 0.99)}
toy = {}
for name, c in sched.items():
    ks, Es = zip(*[best(x, c) for x in X]); slope = np.polyfit(np.log(X), np.log(Es), 1)[0]
    kslope = np.polyfit(np.log(X), np.log(np.array(ks, float)), 1)[0]
    toy[name] = dict(k=[int(v) for v in ks], E=[float(v) for v in Es], exp=float(slope), kexp=float(kslope))
    print(f'{name:32s}: error grows like X^{slope:.3f}, lifts needed ~ X^{kslope:.3f}')
# (2) real primes: |psi(x) - x| / sqrt(x)
N = 100_000_000
sv = np.ones(N + 1, bool); sv[:2] = False
for p in range(2, int(N**.5) + 1):
    if sv[p]: sv[p*p::p] = False
lam = np.zeros(N + 1, np.float64); P = np.nonzero(sv)[0]; lam[P] = np.log(P)
for p in P[P <= int(N**.5) + 1]:
    q = int(p)*int(p)
    while q <= N: lam[q] = math.log(p); q *= int(p)
del sv
psi = np.cumsum(lam); del lam
xs = np.arange(N + 1, dtype=np.float64); dev = np.abs(psi - xs); del psi
edges = np.unique(np.logspace(2, 8, 61).astype(np.int64))
win = []
for a, b in zip(edges[:-1], edges[1:]):
    seg = dev[a:b]/np.sqrt(xs[a:b]); win.append((int(b), float(seg.max())))
print('max |psi(x)-x|/sqrt(x) in windows ending at 1e4, 1e5, 1e6, 1e7, 1e8:',
      [round(v, 3) for b, v in win if b in (10**4, 10**5, 10**6, 10**7, 10**8)] or [round(v, 3) for _, v in win[::10]])
json.dump(dict(X=X.tolist(), toy=toy, win=win), open('lifts.json', 'w'))
