"""A net that follows the wobble: knots = even fence (offset theta0 on M steps) with each of the n-1 roots shifted by
its own jitter, chosen from J evenly spaced levels in [-a*Delta, +a*Delta]. Number of knots M * J^(n-1).
  hearing : at each height, snap the angles of the n-1 nearest true zeros to the nearest knot; heard if that knot's
            form is negative with the nearest zero planted at 1/2 + delta (and, as reference, the exact closed form)
  cost    : sample of random knots; empirical E_T max_knot |p|^2 / min pressure^2 (Markov share for the whole net),
            next to one knot's; and log10 of the knot count (what a union bound would multiply by)
Usage: python3 wobble.py T_lo T_hi spacing [heights]"""
import sys, math, numpy as np
sys.argv = sys.argv[:5]
import fixeddir as F
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); M, a = 16, 0.5; n1 = F.n - 1
jj = np.arange(n1) - (n1 - 1)/2
def vec(angles):
    v = np.conj(np.poly(np.exp(1j*np.asarray(angles)))[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
def snap(angles, J):
    th0 = np.round(np.mean(angles - jj*Dl)/(Dl/M))*(Dl/M); base = th0 + jj*Dl
    if J is None: return angles
    if J == 1: return base
    step = 2*a*Dl/(J - 1); e = np.clip(np.round((angles - base)/step), -(J - 1)//2, (J - 1)//2)
    return base + e*step
q = lambda v, Mx: (np.conj(v) @ Mx @ v).real
gam_all = F.gam_all; dels = (0.05, 0.1, 0.2)
print(f"T in [{F.Tlo:g},{F.Thi:g}], n = {F.n} bumps, {n1} roots, step Delta = {Dl:.3f} rad, jitter within +-{a} Delta")
print(f"  {'jitter levels J':>15} {'log10 knots':>11}   heard at delta " + "  ".join(f"{d:4.2f}" for d in dels) + "   net share (empirical, 3000 sampled knots)")
rng = np.random.default_rng(3)
for J in [None if j == "0" else int(j) for j in __import__("os").environ.get("JS", "1,3,5,9,17,0").split(",")]:
    heard = {d: [] for d in dels}
    for i, T in enumerate(F.Ts):
        g = gam_all[np.abs(gam_all - T) < 40]; near = np.sort(g[np.argsort(np.abs(T - g))[:n1]])[::-1]
        v = vec(snap((T - near)*F.sp, J))
        for d in dels: heard[d].append(q(v, F.Md[d][i]) < 0)
    if J is None:
        print(f"  {'exact (no net)':>15} {'-':>11}   " + "  ".join(f"{np.mean(heard[d]):4.2f}" for d in dels)); continue
    S = int(__import__("os").environ.get("NSAMP", 3000))
    th0 = rng.integers(0, M, S)*(Dl/M) - Dl/2; lev = (rng.integers(0, J, (S, n1)) - (J - 1)/2)*(2*a*Dl/(J - 1) if J > 1 else 0)
    V = np.array([vec(t + jj*Dl + l) for t, l in zip(th0, lev)])
    P = np.array(F.Ps); M0 = np.array(F.M0)
    pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; mv = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real
    pim = (mv - pv).min(); share_net = np.mean(np.max(pv**2, 0))/pim**2; share_one = np.mean(pv**2)/pim**2
    print(f"  {J:15d} {math.log10(M) + n1*math.log10(J):11.1f}   " + "  ".join(f"{np.mean(heard[d]):4.2f}" for d in dels) + f"   {share_net:.2f}  (one knot {share_one:.2f}; min pressure {pim:.2f})")
