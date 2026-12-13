"""Facet design vs the net's slack. For one design (spacing, reach factor): hearing with the exact closed-form direction
and with the wobble net (J = 9, snapped), and the net's slack 1 - E Y with one-sided share (sampled knots).
Usage: REACHF=1.1 python3 design.py T_lo T_hi spacing heights samples"""
import sys, math, numpy as np
S = int(sys.argv[5]); sys.argv = sys.argv[:5]
import fixeddir as F
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); M, a, J = 16, 0.5, 9; n1 = F.n - 1; jj = np.arange(n1) - (n1 - 1)/2
def vec(ang):
    v = np.conj(np.poly(np.exp(1j*np.asarray(ang)))[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
def snap(ang):
    th0 = np.round(np.mean(ang - jj*Dl)/(Dl/M))*(Dl/M); base = th0 + jj*Dl; st = 2*a*Dl/(J - 1)
    return base + np.clip(np.round((ang - base)/st), -(J - 1)//2, (J - 1)//2)*st
q = lambda v, Mx: (np.conj(v) @ Mx @ v).real; dels = (0.05, 0.1)
hx = {d: [] for d in dels}; hn = {d: [] for d in dels}
for i, T in enumerate(F.Ts):
    g = F.gam_all[np.abs(F.gam_all - T) < 40]; near = np.sort(g[np.argsort(np.abs(T - g))[:n1]])[::-1]; ang = (T - near)*F.sp
    vx, vn = vec(ang), vec(snap(ang))
    for d in dels: hx[d].append(q(vx, F.Md[d][i]) < 0); hn[d].append(q(vn, F.Md[d][i]) < 0)
rng = np.random.default_rng(5); th0 = rng.integers(0, M, S)*(Dl/M) - Dl/2; lev = (rng.integers(0, J, (S, n1)) - (J - 1)/2)*(2*a*Dl/(J - 1))
V = np.array([vec(t + jj*Dl + l) for t, l in zip(th0, lev)]); P = np.array(F.Ps); M0 = np.array(F.M0)
pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; pi = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real - pv
Y = (-pv/pi).max(0)
print(f"spacing {F.sp:.1f}  reach {(F.n-1)*F.sp+2:5.2f} ({(F.n-1)*F.sp/math.log(F.Tlo)+2/math.log(F.Tlo):.2f} log T)  n {F.n:2d}  | heard d=.05/.10 exact {np.mean(hx[.05]):.2f}/{np.mean(hx[.1]):.2f}"
      f"  net {np.mean(hn[.05]):.2f}/{np.mean(hn[.1]):.2f} | slack 1-EY {1-Y.mean():.3f}  one-sided {np.mean(np.clip(Y,0,None)**2):.3f}  min pressure {pi.min():.2f}")
