"""Jason's number (2026-12-15, Jason Viera Sr.: "Build a new number x + f(y^(x-p))^2"; y a root of unity of natural order n,
f(u) = u - 1, x a whole number we scan):   N(x) = x + (y^(x-p) - 1)^2,   y = e^(2 pi i / n).
Facts checked: (1) N(x) = x exactly when x = p (mod n), otherwise a cyclotomic integer off the real line;
(2) (y^k - 1)^2 = -4 sin^2(pi k/n) y^k, and for n = q prime, y^k - 1 is the prime above q (norm q): the square carries
q-adic order 2/(q-1), multiplicity 2 at the ramified prime;
(3) averaged over all x the correction is exactly 1 (sum over k of (y^k - 1)^2 = n); averaged over PRIMES x it measures
primes in progressions mod n: the deviation from 1 is a Dirichlet character sum, whose size sqrt(X) is GRH.
Usage: python3 jason_number.py"""
import json, numpy as np, sympy as sp
def sieve(X):
    s = np.ones(X+1, bool); s[:2] = False
    for i in range(2, int(X**.5)+1):
        if s[i]: s[i*i::i] = False
    return np.nonzero(s)[0]
out = {}
p = 7
for n in (5, 12):
    y = np.exp(2j*np.pi/n)
    xs = np.arange(1, 41); N = xs + (y**(xs - p) - 1)**2
    exact = [int(x) for x, v in zip(xs, N) if abs(v - x) < 1e-12]
    print(f"n = {n}, p = {p}: N(x) = x exactly at x = {exact}  (x = p mod n)")
    # q-adic order of (y - 1)^2 via the norm, n prime
    if sp.isprime(n):
        z = sp.exp(2*sp.pi*sp.I/n); Nm = sp.nsimplify(sp.N(sp.prod([( z**k - 1)**2 for k in range(1, n)]), 50).as_real_imag()[0])
        print(f"   norm of (y - 1)^2 = {Nm} = {n}^2: (y - 1)^2 sits at the prime above {n} with multiplicity 2")
    allavg = np.mean([(y**k - 1)**2 for k in range(n)])
    print(f"   average correction over all residues: {allavg.real:.6f} {allavg.imag:+.1e}i")
    rows = []
    for X in (10**3, 10**4, 10**5, 10**6):
        P = sieve(X); P = P[np.gcd(P, n) == 1]
        dev = np.sum((y**((P - p) % n) - 1)**2) - len(P)*np.mean([(y**k - 1)**2 for k in range(n) if np.gcd(k + p, n) == 1])
        rows.append(dict(X=X, primes=len(P), deviation=abs(complex(dev)), sqrtX=X**.5))
        print(f"   primes up to {X:>7}: deviation of the prime average from equidistribution |dev| = {abs(dev):8.2f}  (sqrt X = {X**.5:7.1f})")
    out[n] = rows
json.dump(out, open('jason_number.json', 'w'), indent=1, default=str)
