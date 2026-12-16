"""Jason Viera Sr.'s deformed quadratic step (2026-12-15): for a prime p, a generator tau with an infinitesimal error eps:
    tau^2 = p + eps,  eps^2 = 0.
Since eps = tau^2 - p, the ring is R_p = Z[tau] / ((tau^2 - p)^2): Z[sqrt p] with a doubled (non-reduced) structure.
Checks: (1) the residue ring R_p/(tau) (Smith normal form of the relations): is it Z/p (as for sqrt p) or Z/p^2?
(2) is the second order free there: does x^p = x hold mod tau for whole numbers x (i.e. mod p^2)? share that pass;
(3) archimedean side: every map to the complex numbers sends eps to 0 (C has no nilpotents), so sizes see only Z[sqrt p].
Usage: python3 deformed_root.py"""
import json, sympy as sp
from sympy.matrices.normalforms import smith_normal_form
t = sp.symbols('t'); out = {}
for p in (2, 3, 5, 7, 11):
    mod = sp.Poly((t**2 - p)**2, t)                     # R_p as Z-module with basis 1, t, t^2, t^3
    def vec(poly):
        r = sp.Poly(poly, t).rem(mod).all_coeffs()[::-1]; return [int(c) for c in r] + [0]*(4 - len(r))
    # ideal (tau) as a Z-lattice: tau * basis
    gens = [vec(t*t**i) for i in range(4)]
    snf = smith_normal_form(sp.Matrix(gens), domain=sp.ZZ)
    diag = [abs(int(snf[i, i])) for i in range(4)]
    quot = [d for d in diag if d != 1]
    # Fermat second order inside R/(tau): R/(tau) = Z/(prod), compare x^p - x mod that
    m = 1
    for d in quot: m *= d
    passes = sum(1 for x in range(m) if (pow(x, p, m) - x) % m == 0)
    out[p] = dict(residue_ring=f"Z/{m}", invariant_factors=diag, fermat_holds_share=passes/m, expected_if_free=1.0, one_over_p=1/p)
    print(f"p = {p:2d}: R_p/(tau) = Z/{m} (= Z/p^2: {m == p*p}); x^p = x mod tau holds for {passes}/{m} = {passes/m:.3f} of x "
          f"(1/p = {1/p:.3f}; free would be 1)")
print("archimedean side: complex embeddings kill eps, so |.| sees only Z[sqrt p]: the doubled part has no size.")
json.dump(out, open('deformed_root.json', 'w'), indent=1)
