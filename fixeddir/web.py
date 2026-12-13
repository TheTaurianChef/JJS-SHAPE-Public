"""Spider-web net: like the wobble net, but each root's J offset levels are packed near the even fence and spread
toward the edge: level u in [-1, 1] maps to offset a*Delta*sign(u)*|u|^p (p = 1 is the even wobble net, p = 2, 3 webs).
Reports, for J levels: where the real zeros' offsets actually sit, hearing (snap the nearest zeros to the nearest knot,
nearest zero planted at 1/2 + delta), and the net's one-sided cost (sampled knots): 1 - E Y and E(Y+)^2.
Usage: python3 web.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
import fixeddir as F
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); M, a = 16, 0.5; n1 = F.n - 1; jj = np.arange(n1) - (n1 - 1)/2
def vec(ang):
    v = np.conj(np.poly(np.exp(1j*np.asarray(ang)))[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
def levels(J, p): u = np.linspace(-1, 1, J); return a*Dl*np.sign(u)*np.abs(u)**p
def snap(ang, lev):
    th0 = np.round(np.mean(ang - jj*Dl)/(Dl/M))*(Dl/M); base = th0 + jj*Dl; off = ang - base
    return base + lev[np.argmin(np.abs(off[:, None] - lev[None, :]), 1)], off
q = lambda v, Mx: (np.conj(v) @ Mx @ v).real; dels = (0.05, 0.1, 0.2)
offs = []
for T in F.Ts:
    g = F.gam_all[np.abs(F.gam_all - T) < 40]; near = np.sort(g[np.argsort(np.abs(T - g))[:n1]])[::-1]
    offs.append(snap((T - near)*F.sp, levels(3, 1))[1])
offs = np.abs(np.concatenate(offs))/Dl
print(f"T in [{F.Tlo:g},{F.Thi:g}], {F.n} bumps; real zeros' offsets from the even fence (in zero gaps): median {np.median(offs):.3f}, 90th pct {np.percentile(offs,90):.3f}, max {offs.max():.3f}")
print(f"  {'net':22s}  heard at delta " + " / ".join(map(str, dels)) + "   slack 1-EY   one-sided")
P = np.array(F.Ps); M0 = np.array(F.M0); rng = np.random.default_rng(5); S = 6000
for J in (5, 9):
    for p, name in ((1, 'even wobble'), (2, 'web, p = 2'), (3, 'web, p = 3')):
        lev = levels(J, p); hd = {d: [] for d in dels}
        for i, T in enumerate(F.Ts):
            g = F.gam_all[np.abs(F.gam_all - T) < 40]; near = np.sort(g[np.argsort(np.abs(T - g))[:n1]])[::-1]
            v = vec(snap((T - near)*F.sp, lev)[0])
            for d in dels: hd[d].append(q(v, F.Md[d][i]) < 0)
        th0 = rng.integers(0, M, S)*(Dl/M) - Dl/2; L = lev[rng.integers(0, J, (S, n1))]
        V = np.array([vec(t + jj*Dl + l) for t, l in zip(th0, L)])
        pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; pk = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real - pv
        Y = (-pv/pk).max(0)
        print(f"  J={J} {name:16s}  " + " / ".join(f"{np.mean(hd[d]):.2f}" for d in dels) + f"            {1-Y.mean():.3f}       {np.mean(np.clip(Y,0,None)**2):.3f}")
