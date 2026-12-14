"""Amplified family (2026-12-14, Jason Viera Sr.: change how the family connects back to zeta; "make it an array, keep the
values in the array, and mark them by rank").
Zeta is the trivial-character member of the Dirichlet family. Amplification (Duke-Friedlander-Iwaniec): weight each
character by |A(chi)|^2, A(chi) = sum_{l <= L, l prime} chi(l), so the trivial character (A = pi(L)) dominates.
(1) Weight check on real characters mod a prime q: zeta's share f = |A(chi0)|^2 / sum_chi |A(chi)|^2.
    Orthogonality gives exactly  f = pi(L) / (q - 1) when L < q (sum over chi includes chi0); grows like L/Q^2 for a family of size ~Q^2.
(2) Reach. Family pair correlation at height T comes from the hybrid large sieve:
       sum_{q <= Q} sum_chi* int_0^T |sum_{n <= N} c_n chi(n) n^{-it}|^2 << (Q^2 T + N) sum |c_n|^2.
    The pair statistic of the amplified family is a square of length N = X L (primes p up to X times amplifier l up to L),
    so the diagonal dominates only for X L <= Q^2 T:  X <= Q^2 T / L.
    In exponents (Q = T^a, L = T^b), zeta's reach in its own units is  alpha = log X / log T = 1 + 2a - b,
    and zeta's weight is f ~ T^b / (T^b + T^{2a}): zeta dominates only when b >= 2a, and then alpha <= 1.
    The amplifier spends EXACTLY the extra reach the family bought:  X * f <~ T  (up to logs). Conservation, not a leak.
Usage: python3 amplify.py  (writes amplify.json: one record per setting, ranked by reach among settings where zeta
dominates, f >= 1/2; settings where zeta does not dominate are ranked after, by f)"""
import json, math, numpy as np
from sympy import primerange, primitive_root

def weight_check(q=2003, Ls=(50, 500, 2000, 5000, 20000)):
    g = primitive_root(q); ind = {}; x = 1
    for k in range(q - 1): ind[x] = k; x = x*g % q                   # discrete log
    out = []
    for L in Ls:
        ls = [l for l in primerange(2, L + 1) if l % q]
        k = np.array([ind[l % q] for l in ls]); j = np.arange(q - 1)
        A = np.exp(2j*np.pi*np.outer(j, k)/(q - 1)).sum(1)           # A(chi_j), chi_0 = j = 0
        w = np.abs(A)**2; f = w[0]/w.sum(); pi = len(ls)
        out.append(dict(q=q, L=L, pi_L=pi, f_measured=float(f), f_formula=pi/(q - 1) if L < q else None))
        print(f"  q = {q}, L = {L:6d}, pi(L) = {pi:5d}: zeta share f = {f:.4f}"
              + (f"  (formula {pi/(q - 1):.4f})" if L < q else "  (L > q: collisions)"), flush=True)
    return out

def array(T_exp=12):
    rows = []
    for a in (0.0, 0.25, 0.5, 1.0):                                  # family size Q = T^a
        for b in sorted({0.0, a, 2*a - 0.1, 2*a, 2*a + 0.1, 2*a + 0.5} - {-0.1}):
            if b < 0: continue
            alpha = 1 + 2*a - b                                       # reach in zeta's units
            logf = -math.log10(1 + 10**(T_exp*(2*a - b)))             # log10 of zeta's weight at T = 10^T_exp
            rows.append(dict(family_exp_a=a, amplifier_exp_b=round(b, 3), reach_alpha=round(alpha, 3),
                             zeta_weight_log10=round(logf, 2), zeta_dominates=bool(logf >= -math.log10(2)),
                             past_wall_for_zeta=bool(alpha > 1 and logf >= -math.log10(2))))
    dom = sorted([r for r in rows if r['zeta_dominates']], key=lambda r: -r['reach_alpha'])
    rest = sorted([r for r in rows if not r['zeta_dominates']], key=lambda r: -r['zeta_weight_log10'])
    for i, r in enumerate(dom + rest, 1): r['rank'] = i
    return dom + rest

if __name__ == "__main__":
    print("(1) amplifier weight on real characters:")
    wc = weight_check()
    print("(2) array (T = 10^12), ranked: zeta-dominated settings by reach, then the rest by zeta's weight")
    arr = array()
    print(" rank  a(Q=T^a)  b(L=T^b)  reach alpha  zeta weight  zeta dominates  past wall for zeta")
    for r in arr:
        print(f" {r['rank']:4d}  {r['family_exp_a']:7.2f}  {r['amplifier_exp_b']:7.2f}  {r['reach_alpha']:10.2f}"
              f"   10^{r['zeta_weight_log10']:<7.2f} {str(r['zeta_dominates']):>12s}  {str(r['past_wall_for_zeta']):>12s}")
    json.dump(dict(weight_check=wc, array=arr), open('amplify.json', 'w'), indent=1)
