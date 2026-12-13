"""Slack at ordinary heights vs exceptional ones (the exception map). Height T is exceptional (strict) if the zero gap
containing it exceeds 2 mean gaps or the 8 nearest zeros include a pair closer than 0.4; (loose) gap > 1.5 or pair < 0.4.
Wobble net (J = 9, 8,000 knots), T 1000-1500, 300 heights: slack 1 - Y, the weakest direction's slack room/pressure,
and hearing delta = 0.1 through the net.
Usage: python3 ordinary.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); M, a, J = 16, 0.5, 9; n1 = F.n - 1; jj = np.arange(n1) - (n1 - 1)/2
def vec(ang):
    v = np.conj(np.poly(np.exp(1j*np.asarray(ang)))[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
def snap(ang):
    th0 = np.round(np.mean(ang - jj*Dl)/(Dl/M))*(Dl/M); base = th0 + jj*Dl; st = 2*a*Dl/(J - 1)
    return base + np.clip(np.round((ang - base)/st), -(J - 1)//2, (J - 1)//2)*st
z = np.sort(F.gam_all); ng = lambda g1, g0: (g1 - g0)*math.log(((g1 + g0)/2)/(2*math.pi))/(2*math.pi)
gT, pair = [], []
for T in F.Ts:
    k = np.searchsorted(z, T); gT.append(ng(z[k], z[k-1]))
    nz = np.sort(z[np.argsort(np.abs(z - T))[:8]]); pair.append(min(ng(nz[i+1], nz[i]) for i in range(7)))
gT, pair = np.array(gT), np.array(pair)
rng = np.random.default_rng(5); S = 8000
th0 = rng.integers(0, M, S)*(Dl/M) - Dl/2; lev = (rng.integers(0, J, (S, n1)) - (J - 1)/2)*(2*a*Dl/(J - 1))
V = np.array([vec(t + jj*Dl + l) for t, l in zip(th0, lev)]); P = np.array(F.Ps); M0 = np.array(F.M0)
pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; pk = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real - pv
netslack = 1 - (-pv/pk).max(0)
weak = []; heard = []
for i, T in enumerate(F.Ts):
    w, Vw = la.eigh(F.M0[i], F.K0); v = Vw[:, 0]; nv = (np.conj(v) @ F.K0 @ v).real
    weak.append(w[0]/((np.conj(v) @ (F.M0[i] - F.Ps[i]) @ v).real/nv))
    gg = F.gam_all[np.abs(F.gam_all - T) < 40]; near = np.sort(gg[np.argsort(np.abs(T - gg))[:n1]])[::-1]
    u = vec(snap((T - near)*F.sp)); heard.append((np.conj(u) @ F.Md[0.1][i] @ u).real < 0)
weak, heard = np.array(weak), np.array(heard)
print(f"T in [{F.Tlo:g},{F.Thi:g}], {len(F.Ts)} heights, {F.n} bumps, wobble net J = 9")
for label, exc in (("strict (gap > 2 or pair < 0.4)", (gT > 2) | (pair < 0.4)), ("loose (gap > 1.5 or pair < 0.4)", (gT > 1.5) | (pair < 0.4))):
    print(f"  {label}: {exc.mean()*100:.0f}% of heights exceptional")
    for name, m in (("ordinary", ~exc), ("exceptional", exc)):
        if m.sum() == 0: continue
        print(f"    {name:12s} net slack median {np.median(netslack[m])*100:5.2f}% worst {netslack[m].min()*100:5.3f}% | weakest-direction slack median {np.median(weak[m])*100:6.3f}% worst {weak[m].min()*100:6.4f}% | heard d=0.1 {heard[m].mean():.2f}")
ordm = ~((gT > 1.5) | (pair < 0.4)); i = np.argmin(netslack + 9*(~ordm))
print(f"  thinnest ordinary height: T = {F.Ts[i]:.2f}, gap there {gT[i]:.2f}, closest pair nearby {pair[i]:.2f}, net slack {netslack[i]*100:.3f}%")
