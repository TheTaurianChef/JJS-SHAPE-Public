# Remove the pole of zeta (the smooth "all primes" term) before reading the zeta zeros.
import numpy as np, json
from scipy.signal import find_peaks
d = json.load(open('six.json')); zz = d['zeta']
X = 10_000_000
sv = np.ones(X+1, bool); sv[:2] = False
for i in range(2, int(X**.5)+1):
    if sv[i]: sv[i*i::i] = False
P = np.nonzero(sv)[0]
t = np.linspace(1, 60, 5901)
def specc(pr, X):
    p = pr[pr <= X].astype(float); a = np.log(p)/np.sqrt(p)*(1-p/X); lp = np.log(p)
    out = np.empty(len(t), complex)
    for i0 in range(0, len(t), 200):
        tt = t[i0:i0+200]; out[i0:i0+200] = np.exp(-1j*np.outer(tt, lp)) @ a
    s = 0.5 - 1j*t   # integral of (1 - x/X) x^(-1/2 - it) dx from 2 to X
    M = (X**s - 2**s)/s - (X**(s+1) - 2**(s+1))/((s+1)*X)
    return np.abs(out - M)
out = {}
for X_ in [10**6, 10**7]:
    A = specc(P, X_); pk, _ = find_peaks(A); top = np.sort(t[pk[np.argsort(A[pk])[::-1][:len(zz)]]])
    err = [min(abs(top - z)) for z in zz]
    print(f'X={X_:.0e}: all lines (pole removed) -> zeta {sum(e < .15 for e in err)}/{len(zz)} (median miss {np.median(err):.3f})')
    out[str(X_)] = dict(A=A[::5].round(3).tolist(), ea=np.round(err, 4).tolist())
d['fixA'] = out; json.dump(d, open('six.json', 'w'))
