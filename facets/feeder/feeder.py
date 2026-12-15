"""Recursive prime-and-zero gap feeder (2026-12-15, Jason Viera Sr.: "How can we affect the problem from the outside using
a recursive prime and zero gap feeder").
Loop: known primes -> detect zeros (dips of the tapered prime sum on the line, up to height H) -> rebuild psi from those
detected zeros (explicit formula) -> keep odd candidates where psi jumps like a prime -> feed the new prime list back.
Only the starting primes are given; every later prime comes from the loop itself (errors included).
Frontier = largest N with the loop's primes up to N exactly right (none missed, none false). Does the frontier grow?
Usage: python3 feeder.py"""
import json, sys, numpy as np
sys.path.insert(0, '../triangulate')
def sieve(X):
    s = np.ones(X+1, bool); s[:2] = False
    for i in range(2, int(X**.5)+1):
        if s[i]: s[i*i::i] = False
    return np.nonzero(s)[0]
TRUE = set(sieve(5000).tolist())
def dips(P, tmax):
    p = np.array(sorted(P), float); lp = np.log(p); X = p.max()*1.05
    w = p**-0.5*(1-lp/np.log(X))**2
    t = np.linspace(8, tmax, int(40*tmax))
    S = np.cos(np.outer(t, lp)) @ w
    return t[1:-1][(S[1:-1] < S[:-2]) & (S[1:-1] < S[2:])]
def psi(x, g):
    rho = 0.5 + 1j*g; w = np.exp(-(g/g.max())**2*2)
    return x - 2*np.real(np.sum(w*x**rho/rho)) - np.log(2*np.pi) - 0.5*np.log(1-x**-2.0)
def rebuild(g, N):
    c = [2] + list(range(3, N+1, 2))
    return [n for n in c if psi(n+0.45, g) - psi(n-0.45, g) > 0.6*np.log(n)]
def frontier(P):
    S = set(P); top = max(max(P), 1)
    for n in range(2, top+1):
        if (n in S) != (n in TRUE): return n-1
    return top
out = []
for X0, H in ((50, 300), (50, 1000), (200, 1000)):
    P = [p for p in TRUE if p <= X0]; hist = []
    print(f"start: primes up to {X0}, zeros searched up to height {H}")
    for it in range(6):
        g = dips(P, H)
        N = 4*max(P)
        P = rebuild(g, N)
        f = frontier(P); wrong = [n for n in P if n not in TRUE]
        hist.append(dict(it=it+1, zeros=len(g), primes=len(P), frontier=f, false=len(wrong)))
        print(f"  cycle {it+1}: {len(g)} zeros detected -> {len(P)} primes kept up to {N}; correct up to {f}; false {len(wrong)}")
        if not P: break
    out.append(dict(X0=X0, H=H, hist=hist))
json.dump(out, open('feeder.json', 'w'), indent=1)
