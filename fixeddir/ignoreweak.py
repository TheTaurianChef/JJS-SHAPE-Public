"""Ignore the weakest facets (heights inside the widest zero gaps) and work backwards from what is left.
Wobble net (J = 9), dephased frame, T 1000-1500. For the kept heights: measured one-sided net share E(Y+)^2, slack 1 - E Y,
worst slack, and hearing (delta = 0.1); and what that does to the provable side: a mean-value bound averages over ALL
heights, so restricted to a kept fraction f it can only grow, by up to 1/f, unless the prime side itself is smaller there.
Usage: python3 ignoreweak.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
import fixeddir as F
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); M, a, J = 16, 0.5, 9; n1 = F.n - 1; jj = np.arange(n1) - (n1 - 1)/2
def vec(ang):
    v = np.conj(np.poly(np.exp(1j*np.asarray(ang)))[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
def snap(ang):
    th0 = np.round(np.mean(ang - jj*Dl)/(Dl/M))*(Dl/M); base = th0 + jj*Dl; st = 2*a*Dl/(J - 1)
    return base + np.clip(np.round((ang - base)/st), -(J - 1)//2, (J - 1)//2)*st
z = np.sort(F.gam_all); gap = 2*math.pi/math.log(Tm/(2*math.pi))
gT = np.array([(z[np.searchsorted(z, T)] - z[np.searchsorted(z, T) - 1])/gap for T in F.Ts])
rng = np.random.default_rng(5); S = 8000
th0 = rng.integers(0, M, S)*(Dl/M) - Dl/2; lev = (rng.integers(0, J, (S, n1)) - (J - 1)/2)*(2*a*Dl/(J - 1))
V = np.array([vec(t + jj*Dl + l) for t, l in zip(th0, lev)]); P = np.array(F.Ps); M0 = np.array(F.M0)
pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; pk = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real - pv
Y = (-pv/pk).max(0); p2 = (pv**2).mean(0)
heard = []
for i, T in enumerate(F.Ts):
    gg = F.gam_all[np.abs(F.gam_all - T) < 40]; near = np.sort(gg[np.argsort(np.abs(T - gg))[:n1]])[::-1]
    v = vec(snap((T - near)*F.sp)); heard.append((np.conj(v) @ F.Md[0.1][i] @ v).real < 0)
heard = np.array(heard)
print(f"T in [{F.Tlo:g},{F.Thi:g}], {len(F.Ts)} heights, wobble net J = 9, {S} sampled knots")
print(f"  {'heights kept':28s} {'net share':>9} {'slack 1-EY':>11} {'worst slack':>12} {'heard d=0.1':>12} {'prime size kept/all':>20}")
for drop in (0, 10, 25, 50):
    keep = gT <= np.percentile(gT, 100 - drop) if drop else np.ones(len(gT), bool)
    yk = Y[keep]
    print(f"  {'all' if not drop else f'drop widest {drop}% of gaps':28s} {np.mean(np.clip(yk,0,None)**2):9.3f} {1-yk.mean():11.3f} {1-yk.max():12.4f} {heard[keep].mean():12.2f} {p2[keep].mean()/p2.mean():20.3f}")
