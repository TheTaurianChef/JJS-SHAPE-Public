"""A self-calling zero finder that asks for more only where something is missing (2026-12-15, Jason Viera Sr.: "We want the
function to call itself when it needs more or less of what it is missing").
The 'what is missing' signal comes from OUTSIDE the primes: the Riemann-von Mangoldt count N(t) ~ theta(t)/pi + 1 says how
many zeros each short segment should hold (Turing's method uses the same check). For each segment of [1000, 1100]:
detect dips of the tapered prime sum with primes up to X; if the dip count disagrees with the expected count, the function
calls itself on that segment with 10x more primes (up to 1e6). Cost = sum over segments of (number of prime powers used x
segment length). Compared with using the same X everywhere.  Usage: python3 adaptive.py"""
import json, numpy as np, mpmath as mp
from sympy import primerange
Z = np.load('../../data/zeros1500.npy'); T0, T1, SEG = 1000, 1100, 5
z = Z[(Z > T0) & (Z < T1)]
LAM = {}
def lam(X):
    if X not in LAM:
        ns, L = [], []
        for p in primerange(2, X+1):
            q = p
            while q <= X: ns.append(q); L.append(np.log(p)); q *= p
        LAM[X] = (np.log(np.array(ns, float)), np.array(L))
    return LAM[X]
def dips(a, b, X):
    ln, L = lam(X); t = np.arange(a-1, b+1, 0.02)
    w = L*np.exp(-ln/2)*(1-ln/np.log(X))**2
    S = np.cos(np.outer(t, ln)) @ w
    d = t[1:-1][(S[1:-1] < S[:-2]) & (S[1:-1] < S[2:])]
    return d[(d >= a) & (d < b)]
def expected(a, b): return round(float((mp.siegeltheta(b) - mp.siegeltheta(a))/mp.pi))
def finder(a, b, X, calls):
    d = dips(a, b, X); calls.append((a, b, X, len(lam(X)[0])))
    if len(d) == expected(a, b) or X >= 10**6: return list(d)
    return finder(a, b, X*10, calls)            # the function calls itself, asking for more
def score(found):
    found = np.array(found)
    rec = np.mean([np.min(np.abs(found - g)) < .2 for g in z]); pre = np.mean([np.min(np.abs(z - e)) < .2 for e in found])
    return float(rec), float(pre)
out = {}
print(f"{len(z)} true zeros in ({T0}, {T1}); segments of length {SEG}")
for X in (10**3, 10**4, 10**5, 10**6):
    found = [x for a in range(T0, T1, SEG) for x in dips(a, a+SEG, X)]
    r, p = score(found); cost = len(lam(X)[0])*(T1-T0)
    out[f'uniform {X}'] = dict(recall=r, precision=p, cost=cost)
    print(f"uniform X = {X:>7}: recall {r:.2f}, precision {p:.2f}, cost {cost:.2e}")
calls = []; found = []
for a in range(T0, T1, SEG): found += finder(a, a+SEG, 10**3, calls)
r, p = score(found); cost = sum(n*(b-a) for a, b, X, n in calls)
levels = {X: sum(1 for c in calls if c[2] == X) for X in (10**3, 10**4, 10**5, 10**6)}
out['adaptive'] = dict(recall=r, precision=p, cost=cost, calls_by_X={str(k): v for k, v in levels.items()})
print(f"adaptive (self-calling): recall {r:.2f}, precision {p:.2f}, cost {cost:.2e}; segments needing each X: {levels}")
json.dump(out, open('adaptive.json', 'w'), indent=1)
