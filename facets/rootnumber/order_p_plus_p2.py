"""Jason's number with the root of unity's order set to n = p + p^2 = p(p+1) (2026-12-15, Jason Viera Sr.: "So set the
value to p^1 + p^2"). For each k, the norm of (y^k - 1)^2 with y = e^(2 pi i/n): it is q^(2 phi(n)/phi(m)) when y^k has
prime-power order m = q^a, and 1 (a unit: no multiplicity anywhere) when the order of y^k has two different prime factors.
Usage: python3 order_p_plus_p2.py"""
import json, math, sympy as sp
from sympy.polys.polytools import resultant
x = sp.symbols('x'); out = {}
for p in (2, 3, 5, 7, 11):
    n = p + p*p; Phi = sp.cyclotomic_poly(n, x); tally = {}
    for k in range(1, n):
        m = n // math.gcd(n, k)
        norm = abs(int(resultant(Phi, sp.expand((x**k - 1)**2), x)))   # norm of (y^k - 1)^2 over Q(zeta_n)
        f = sp.factorint(norm); key = ' '.join(f'{q}^{e}' for q, e in sorted(f.items())) or '1 (unit)'
        tally.setdefault(m, key)
    units = sorted(m for m, v in tally.items() if v == '1 (unit)')
    nonunit = {m: v for m, v in tally.items() if v != '1 (unit)'}
    out[n] = dict(p=p, unit_orders=units, nonunit=nonunit)
    print(f"p = {p:2d}, n = p + p^2 = {n:3d} = {sp.factorint(n)}: (y^k - 1)^2 is a UNIT for orders {units}; "
          f"multiplicity only for prime-power orders {nonunit}")
json.dump(out, open('order_p_plus_p2.json', 'w'), indent=1)
