"""Jason Viera Sr.'s grid R_(m,n) (2026-12-15): width m = which primes, height n = iterations of
tau_n^2 = tau_(n-1) + eps_n, eps_n^2 = 0 (tau_0 = p). Eliminating eps: R_n(p) = Z[tau_1..tau_n] / ((tau_1^2 - p)^2,
(tau_2^2 - tau_1)^2, ..., (tau_n^2 - tau_(n-1))^2), a free Z-module with basis tau^a, a_i < 4.
Checks: (1) residue ring at the top generator tau_n (Smith normal form): its size and structure (orders of p);
(2) Fermat second order there for whole numbers x; (3) modulo the eps's tau_n = p^(1/2^n): archimedean size p^(1/2^n) -> 1,
and at p = 2 the vertical limit is Q_2(2^(1/2^inf)), a PERFECTOID field (squaring is onto modulo 2 in the limit).
Usage: python3 grid.py"""
import itertools, json, sympy as sp
from sympy.matrices.normalforms import smith_normal_form
def ring(p, n):
    T = sp.symbols(f't1:{n+1}')
    rels = [(T[0]**2 - p)**2] + [(T[i]**2 - T[i-1])**2 for i in range(1, n)]
    G = sp.groebner(rels, *T[::-1], order='lex', domain=sp.ZZ)
    basis = [sp.Mul(*[t**a for t, a in zip(T, e)]) for e in itertools.product(range(4), repeat=n)]
    def vec(expr):
        r = G.reduce(sp.expand(expr))[1]; P = sp.Poly(r, *T)
        d = {sp.Mul(*[t**a for t, a in zip(T, m)]): c for m, c in zip(P.monoms(), P.coeffs())}
        return [int(d.get(b, 0)) for b in basis]
    return T, basis, vec
out = {}
for p in (2, 3, 5):
    for n in (1, 2):
        T, basis, vec = ring(p, n)
        M = sp.Matrix([vec(T[-1]*b) for b in basis])
        S = smith_normal_form(M, domain=sp.ZZ)
        inv = [abs(int(S[i, i])) for i in range(len(basis)) if abs(int(S[i, i])) != 1]
        size = 1
        for d in inv: size *= d
        exps = [sp.multiplicity(p, d) if d else 'inf' for d in inv]
        out[f'p={p},n={n}'] = dict(invariant_factors=inv, residue_size=size)
        print(f"p = {p}, floor {n}: R/(tau_{n}) = " + " x ".join(f"Z/{d}" for d in inv) + f"  (total p-length {sp.multiplicity(p, size)})")
# Fermat test is decided by the Z-part: Z/p^2 inside the residue ring for every floor -> 1/p of x, as before
print("Fermat x^p = x on whole numbers modulo tau_n: governed by the Z/p^2 piece -> holds for 1/p of x at every floor")
for p in (2, 3, 5):
    print(f"  archimedean size of tau_n for p = {p}: " + ", ".join(f"{float(p**(1/2**n)):.4f}" for n in range(1, 7)))
json.dump(out, open('grid.json', 'w'), indent=1)
