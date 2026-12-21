# Six-line decoder: primes read as hexagram lines (6k+1 solid, 6k-1 broken) -> zeros of zeta and of L(s, chi_3).
import numpy as np, json, mpmath as mp
from scipy.signal import find_peaks
X = 10_000_000
sv = np.ones(X+1, bool); sv[:2] = False
for i in range(2, int(X**.5)+1):
    if sv[i]: sv[i*i::i] = False
P = np.nonzero(sv)[0]
t = np.linspace(1, 60, 5901)
def spec(pr, w, X):
    m = pr <= X; p = pr[m].astype(float); a = w[m]*np.log(p)/np.sqrt(p)*(1-p/X)   # taper
    lp = np.log(p); out = np.empty(len(t))
    for i0 in range(0, len(t), 200):
        tt = t[i0:i0+200]; out[i0:i0+200] = np.abs(np.exp(-1j*np.outer(tt, lp)) @ a)
    return out
chi = np.where(P % 6 == 1, 1.0, np.where(P % 6 == 5, -1.0, 0.0))
# true zeros
zz = [float(mp.zetazero(k).imag) for k in range(1, 20)]; zz = [z for z in zz if z < 60]
mp.mp.dps = 20
L = lambda s: mp.dirichlet(s, [0, 1, -1])
lz = []
ts = np.arange(1, 60.5, 0.05); vals = [abs(L(0.5+1j*x)) for x in ts]
for i in range(1, len(ts)-1):
    if vals[i] < vals[i-1] and vals[i] < vals[i+1] and vals[i] < 0.3:
        r = mp.findroot(lambda y: L(0.5+1j*y), ts[i]); lz.append(float(mp.re(r)))
lz = sorted(set(round(z, 4) for z in lz))
print('zeta zeros', [round(z, 3) for z in zz]); print('L(chi_3) zeros', lz)
def match(S, Z, k):
    pk, _ = find_peaks(S); top = np.sort(t[pk[np.argsort(S[pk])[::-1][:k]]])
    err = [min(abs(top - z)) for z in Z]; return top, err
res = {}
for X_ in [10**6, 10**7]:
    A = spec(P, np.ones(len(P)), X_); B = spec(P, chi, X_)
    ta, ea = match(A, zz, len(zz)); tb, eb = match(B, lz, len(lz))
    print(f'X={X_:.0e}: all lines -> zeta: {sum(e < .15 for e in ea)}/{len(zz)} zeros found (median miss {np.median(ea):.3f})')
    print(f'          solid-minus-broken -> L(chi_3): {sum(e < .15 for e in eb)}/{len(lz)} (median miss {np.median(eb):.3f})')
    # cross check: does B spike at zeta zeros? does A spike at L zeros?
    _, xa = match(B, zz, len(lz)); _, xb = match(A, lz, len(zz))
    print(f'          cross: six-lines at zeta zeros {sum(e < .15 for e in xa)}/{len(zz)}, all-lines at L zeros {sum(e < .15 for e in xb)}/{len(lz)}')
    res[str(X_)] = dict(A=A[::5].round(3).tolist(), B=B[::5].round(3).tolist(), ea=np.round(ea, 4).tolist(), eb=np.round(eb, 4).tolist())
# control: fake primes, random signs (coin flips instead of the sixes)
rng = np.random.default_rng(6)
Bf = spec(P, rng.choice([-1.0, 1.0], len(P)), 10**7); _, ef = match(Bf, lz, len(lz))
print('control, coin-flip lines:', sum(e < .15 for e in ef), '/', len(lz))
json.dump(dict(t=t[::5].round(3).tolist(), zeta=zz, Lz=lz, res=res, coin=Bf[::5].round(3).tolist()), open('six.json', 'w'))
