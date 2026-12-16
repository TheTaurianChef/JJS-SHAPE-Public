"""Glued tower G_(2,inf) with an infinite place, tested with Weil/Connes positivity (2026-12-15, Jason Viera Sr.:
local towers L_p glued by his restricted-product rule; "Yes" to adding L_inf and testing positivity).
The global object that the glue can see is Q (the tau_p do not glue), so the positivity test is Weil's explicit-formula
form on even test functions phi supported in [-L, L]:
  Q(phi_j, phi_k) = 2 phi^_j(i/2) phi^_k(i/2) - g(0) log pi + (1/2pi) int h(r) Re psi(1/4 + ir/2) dr - 2 sum_n w_n Lambda(n)/sqrt n g(log n)
with h = phi^_j phi^_k, g = phi_j * phi_k. The infinite place L_inf enters as the psi (Gamma) term.
Local factors: at a ramified floor-1 prime (tau^2 = p) the local zeta factor is (1 - N(pi)^-s)^-1 with N(pi) = p, identical
to Q_p; the eps-layer is nilpotent and adds nothing to Haar measure or the local factor (w_n = 1): the matrix is unchanged.
Sensitivity test: if eps were counted as extra multiplicity at S = {2, 3, 5, 7} (w = 1 + delta at powers of those primes),
does positivity survive?  Validation first: the form vs the actual sum over zeros.  Usage: python3 glued_weil.py"""
import json, numpy as np
from scipy.special import psi
Z = np.load('../../data/zeros1500.npy')
def basis(L, J=8):
    u = np.linspace(-L, L, 2001); du = u[1]-u[0]
    return u, du, [np.cos(np.pi*(2*j+1)*u/(2*L))*(1-(u/L)**2)**2 for j in range(J)]
def ft(f, u, du, r): return (np.cos(np.outer(r, u)) @ f)*du           # even functions: real transform
def Lam(N):
    out = []
    for n in range(2, N+1):
        f = [p for p in range(2, int(n**.5)+1) if n % p == 0]
        if not f: out.append((n, np.log(n), n))
        else:
            p = f[0]; m = n
            while m % p == 0: m //= p
            if m == 1: out.append((n, np.log(p), p))
    return out
def form(L, w_extra=None, J=8):
    u, du, B = basis(L, J); r = np.linspace(0, 400, 40001); dr = r[1]-r[0]
    H = [ft(b, u, du, r) for b in B]; Hi = [np.sum(b*np.cosh(u/2))*du for b in B]
    dig = np.real(psi(0.25 + 0.5j*r))
    ns = Lam(int(np.exp(2*L))+1); Q = np.zeros((J, J))
    for j in range(J):
        for k in range(j, J):
            gv = np.convolve(B[j], B[k])*du; uu = np.linspace(-2*L, 2*L, len(gv))
            g0 = np.interp(0, uu, gv)
            wt = np.full(len(r), dr); wt[0] = wt[-1] = dr/2                 # trapezoid (the r = 0 endpoint matters)
            arch = (2/(2*np.pi))*np.sum(H[j]*H[k]*dig*wt)                  # r from -inf to inf, even
            pr = sum((1 + (w_extra(p) if w_extra else 0))*lam/np.sqrt(n)*np.interp(np.log(n), uu, gv) for n, lam, p in ns)
            Q[j, k] = Q[k, j] = 2*Hi[j]*Hi[k] - g0*np.log(np.pi) + arch - 2*pr
    return Q, H, r, B, u, du
# validation: diagonal vs zeros
L = 1.0; Q, H, r, B, u, du = form(L)
zs = np.concatenate([Z, -Z]); val = [float(np.sum(ft(b, u, du, zs)**2)) for b in B[:3]]
print("validation (L = 1): form diagonal vs sum over 1500 zeros:", [f"{Q[i,i]:.5f} vs {val[i]:.5f}" for i in range(3)])
out = {}
print("\n  L   | min eigenvalue: plain Q / Jason glue (ramified floor 1, eps nilpotent) | eps counted as extra multiplicity at 2,3,5,7")
for L in (0.5, 1.0, 1.5, 2.0):
    Q0 = form(L)[0]; e0 = np.linalg.eigvalsh(Q0)[0]
    row = dict(plain=e0, jason_glue=e0)
    for d in (0.05, 0.25, 1.0):
        Qd = form(L, lambda p, d=d: d if p in (2, 3, 5, 7) else 0)[0]; row[f'delta={d}'] = np.linalg.eigvalsh(Qd)[0]
    out[L] = row
    print(f"  {L:3.1f} | {e0:+.3e} / {e0:+.3e} (identical)  | delta 0.05: {row['delta=0.05']:+.3e}, 0.25: {row['delta=0.25']:+.3e}, 1.0: {row['delta=1.0']:+.3e}")
json.dump({str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in out.items()}, open('glued_weil.json', 'w'), indent=1)
