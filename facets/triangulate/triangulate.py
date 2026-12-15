"""Triangulating the primes from the wall approximation (2026-12-15, Jason Viera Sr.'s recipe):
1. primes -> smoothed prime sum along the critical line; its dips approximate the zeros ("the wall approximation");
2. rebuild psi(x) from those zeros (Riemann-von Mangoldt explicit formula);
3. take every even number plus one (the odd candidates, plus 2), keep those where the rebuilt psi jumps like a prime.
Compared with the same rebuild from TRUE zeros, and with the true primes.  Usage: python3 triangulate.py"""
import json, numpy as np
Z = np.load('../../data/zeros1500.npy')
def primes(X):
    s = np.ones(X+1, bool); s[:2] = False
    for i in range(2, int(X**.5)+1):
        if s[i]: s[i*i::i] = False
    return np.nonzero(s)[0]
def dips(X, tmax):
    p = primes(X).astype(float); lp = np.log(p); w = p**-0.5*(1-lp/np.log(X))**2
    t = np.linspace(8, tmax, int(40*tmax))
    P = np.array([np.sum(w*np.cos(tt*lp)) for tt in t])
    return np.array([t[i] for i in range(1, len(t)-1) if P[i] < P[i-1] and P[i] < P[i+1]])
def psi(x, g):                                   # explicit formula with zeros 1/2 + i g (and conjugates)
    rho = 0.5 + 1j*np.asarray(g)
    w = np.exp(-(np.asarray(g)/g.max())**2*2)    # gentle taper against Gibbs ringing
    return x - 2*np.real(np.sum(w*x**rho/rho)) - np.log(2*np.pi) - 0.5*np.log(1-x**-2.0)
def call(g, N):
    cands = [2] + [2*k+1 for k in range(1, N//2+1)]  # "even plus one"
    keep = [n for n in cands if psi(n+0.45, g) - psi(n-0.45, g) > 0.6*np.log(n)]
    return keep
true = set(primes(400).tolist()); out = {}
for label, g, N in (("dips from primes <= 1e5, t < 60", dips(10**5, 60), 60),
                    ("true zeros, t < 60", Z[Z < 60], 60),
                    ("true zeros, t < 300", Z[Z < 300], 150),
                    ("true zeros, all 1500 (t < 1981)", Z, 400)):
    keep = call(g, N); tp = [n for n in keep if n in true]
    missed = sorted(set(p for p in true if p <= N) - set(keep)); wrong = [n for n in keep if n not in true]
    print(f"{label}: {len(g)} zeros; odd candidates up to {N}: kept {len(keep)}, true primes {len(tp)}/"
          f"{sum(1 for p in true if p <= N)}; wrongly kept {wrong[:8]}{'...' if len(wrong) > 8 else ''}; missed {missed[:8]}"
          f"{'...' if len(missed) > 8 else ''}", flush=True)
    out[label] = dict(zeros=len(g), N=N, kept=keep, wrong=wrong, missed=missed)
json.dump(out, open('triangulate.json', 'w'), indent=1)
