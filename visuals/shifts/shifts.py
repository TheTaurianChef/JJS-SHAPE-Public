import numpy as np, json
from scipy.special import loggamma
Z = np.load('../../data/zeros1500.npy'); K = len(Z)
def Ns(t): return (np.imag(loggamma(0.25 + 0.5j*t)) - 0.5*t*np.log(np.pi))/np.pi + 1
d = (np.arange(1, K+1) - 0.5) - Ns(Z)                 # true shift of each zero from its slot, in gaps
print('true shifts: RMS', round(float(np.sqrt(np.mean(d**2))), 3), 'max', round(float(np.abs(d).max()), 3))
def primes(n):
    s = np.ones(n+1, bool); s[:2] = False
    for i in range(2, int(n**.5)+1):
        if s[i]: s[i*i::i] = False
    return np.nonzero(s)[0]
def prime_pred(X):
    out = np.zeros(K)
    for p in primes(X):
        m, pm = 1, p
        while pm <= X:
            w = 1 - np.log(pm)/np.log(X) if X > 2 else 1      # smooth taper
            out -= w*np.sin(m*Z*np.log(p))/(m*p**(m/2))/np.pi
            m += 1; pm *= p
    return out
res = {'prime': {}}
for X in [10, 100, 1000, 10**4, 10**5, 10**6]:
    pr = prime_pred(X); c = np.corrcoef(pr, d)[0, 1]
    print(f'primes up to {X:>8}: correlation with the true shifts {c:.3f}'); res['prime'][X] = float(c)
    if X == 10**5: best = pr
# aurora waves: frequencies from the 13 line energies
lam = np.array([337.1, 357.7, 380.5, 391.4, 427.8, 470.9, 486.1, 557.7, 630.0, 636.4, 656.3, 777.4, 844.6])
E = 1239.84/lam; f = np.log(E/E.min() + 1)                # wave "lengths", same role as log p
def design(fr): return np.hstack([np.sin(np.outer(Z, fr)), np.cos(np.outer(Z, fr))])
tr, te = slice(0, 750), slice(750, K)
A = design(f); c_, *_ = np.linalg.lstsq(A[tr], d[tr], rcond=None)
ca_tr = np.corrcoef(A[tr]@c_, d[tr])[0, 1]; ca_te = np.corrcoef(A[te]@c_, d[te])[0, 1]
print(f'aurora waves (26 fitted numbers): fit-half {ca_tr:.3f}, test-half {ca_te:.3f}')
# same fitted test with the first 13 primes as frequencies, for fairness
fp = np.log(primes(41)[:13].astype(float)); Ap = design(fp); cp, *_ = np.linalg.lstsq(Ap[tr], d[tr], rcond=None)
cp_tr = np.corrcoef(Ap[tr]@cp, d[tr])[0, 1]; cp_te = np.corrcoef(Ap[te]@cp, d[te])[0, 1]
print(f'13 primes, fitted the same way: fit-half {cp_tr:.3f}, test-half {cp_te:.3f}')
# 20 random frequency sets
rng = np.random.default_rng(3); rr = []
for _ in range(20):
    fr = np.sort(rng.uniform(f.min(), f.max()+1.5, 13)); Ar = design(fr); cr, *_ = np.linalg.lstsq(Ar[tr], d[tr], rcond=None)
    rr.append(np.corrcoef(Ar[te]@cr, d[te])[0, 1])
print('random frequencies, test-half: median', round(float(np.median(rr)), 3), 'max', round(float(np.max(rr)), 3))
json.dump(dict(d=d.round(4).tolist(), pred=best.round(4).tolist(), prime=res['prime'], aurora=[float(ca_tr), float(ca_te)],
               primes13=[float(cp_tr), float(cp_te)], rand_med=float(np.median(rr)), rand_max=float(np.max(rr)),
               aur_pred=(A@c_).round(4).tolist()), open('shifts.json', 'w'))
