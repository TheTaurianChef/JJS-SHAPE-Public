"""Counting the primes backwards from infinity (2026-12-15, Jason Viera Sr.: "a function that counts the primes backwards
from infinity ... holds the sums of the primes divided by its position in the line, from the outside").
The convergent 'from infinity' sums live at Re s = sigma > 1:  -zeta'/zeta(sigma + it) = sum Lambda(n) n^(-sigma-it),
whose real part dips at every zero gamma by (sigma - 1/2)/((sigma - 1/2)^2 + (t - gamma)^2)  (Hadamard).
Facet-style counting on the critical line instead uses a taper:  sum_{n <= X} Lambda(n) n^(-1/2-it) (1 - log n/log X)^2,
which dips at the zeros (explicit formula: prime side = minus zero side) with width about 2 pi / log X.
Same prime budget X for both. Score on t in [1000, 1100]: recall = share of true zeros with a detected extremum within
0.2, precision = share of extrema that sit within 0.2 of a zero. Also the exact backward function (all primes, X = inf).
Usage: python3 backward_count.py"""
import json, numpy as np, mpmath as mp
from sympy import primerange
Z = np.load('../../data/zeros1500.npy'); T0, T1 = 1000, 1100
z = Z[(Z > T0 + .3) & (Z < T1 - .3)]
t = np.arange(T0, T1, 0.02)
def lam(X):
    ns, L = [], []
    for p in primerange(2, X+1):
        q = p
        while q <= X: ns.append(q); L.append(np.log(p)); q *= p
    return np.array(ns, float), np.array(L)
def score(sig, kind):
    s = sig if kind == 'max' else -sig
    ext = t[1:-1][(s[1:-1] > s[:-2]) & (s[1:-1] > s[2:])]
    ext = ext[(ext > T0 + .3) & (ext < T1 - .3)]
    rec = np.mean([np.min(np.abs(ext - g)) < .2 for g in z]) if len(ext) else 0
    pre = np.mean([np.min(np.abs(z - e)) < .2 for e in ext]) if len(ext) else 0
    return float(rec), float(pre), int(len(ext))
out = []
print(f"{len(z)} true zeros in ({T0}, {T1})")
print("method                         | X      | recall | precision | extrema")
for X in (10**3, 10**4, 10**5):
    n, L = lam(X); ln = np.log(n)
    ph = np.exp(-1j*np.outer(t, ln))
    w = (1 - ln/np.log(X))**2
    A = (ph @ (L*n**-0.5*w)).real
    r = score(A, 'min'); out.append(dict(method='facet line', X=X, recall=r[0], precision=r[1], n=r[2]))
    print(f"facet on the line (taper)      | {X:6d} | {r[0]:.2f}   | {r[1]:.2f}      | {r[2]}")
    for sg in (1.05, 1.25, 1.5):
        B = (ph @ (L*n**-sg)).real
        r = score(B, 'min'); out.append(dict(method=f'backward sigma={sg}', X=X, recall=r[0], precision=r[1], n=r[2]))
        print(f"backward from infinity s={sg:<4} | {X:6d} | {r[0]:.2f}   | {r[1]:.2f}      | {r[2]}")
mp.mp.dps = 15
tt = t[::2]
for sg in (1.05, 1.25, 1.5):
    vals = np.array([float(mp.re(-mp.zeta(mp.mpc(sg, x), derivative=1)/mp.zeta(mp.mpc(sg, x)))) for x in tt])
    s = -vals; ext = tt[1:-1][(s[1:-1] > s[:-2]) & (s[1:-1] > s[2:])]; ext = ext[(ext > T0+.3) & (ext < T1-.3)]
    rec = float(np.mean([np.min(np.abs(ext - g)) < .2 for g in z])) if len(ext) else 0
    pre = float(np.mean([np.min(np.abs(z - e)) < .2 for e in ext])) if len(ext) else 0
    out.append(dict(method=f'exact backward sigma={sg}', X='inf', recall=rec, precision=pre, n=len(ext)))
    print(f"exact backward (all primes) s={sg:<4}| inf    | {rec:.2f}   | {pre:.2f}      | {len(ext)}")
json.dump(out, open('backward_count.json', 'w'), indent=1)
