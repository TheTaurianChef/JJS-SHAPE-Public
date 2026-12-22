"""Fix the danger spots with a team of facets: at each height use whichever of K facets (different bump spacings) has
the most net slack. A proof needs only 'at least one is positive', costing at most K times the share (no need to
locate the danger). Wobble net (J = 9, 16 offsets, 4,000 knots) per facet; T 1000-1500, 120 heights.
Reports the floor (worst height) and median slack for each facet alone and for teams, and hearing (delta 0.1) by the
facet the team picks.
Usage: python3 team.py"""
import math, numpy as np
from diet import Facet
Ts = np.linspace(1000, 1500, 120); Tm = 1250.0
def netslack(sp, n):
    fac = Facet(sp*np.arange(n)); Dl = sp*2*math.pi/math.log(Tm/(2*math.pi)); n1 = n - 1; jj = np.arange(n1) - (n1 - 1)/2
    vec = lambda ang: (lambda v: v/math.sqrt((np.conj(v) @ fac.K @ v).real))(np.conj(np.poly(np.exp(1j*np.asarray(ang)))[::-1]))
    rng = np.random.default_rng(5); S = 4000
    th0 = rng.integers(0, 16, S)*(Dl/16) - Dl/2; lev = (rng.integers(0, 9, (S, n1)) - 4)*(Dl/8)
    V = np.array([vec(t + jj*Dl + l) for t, l in zip(th0, lev)])
    M0 = np.array([fac.form(T) for T in Ts]); P = np.array([fac.P(T) for T in Ts])
    pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; pk = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real - pv
    s = 1 - (-pv/pk).max(0)
    import scipy.linalg as la
    heard = np.array([la.eigvalsh(fac.form(T, 0.1), fac.K)[0] < 0 for T in Ts])      # the facet can hear it at all
    return s, heard
designs = [(0.70, 9), (0.80, 8), (0.90, 7), (1.00, 7)]
res = {d: netslack(*d) for d in designs}
print("T 1000-1500, 120 heights; net slack = 1 - worst knot's push/pressure")
for d in designs:
    s, h = res[d]; print(f"  spacing {d[0]:.2f}, {d[1]} bumps alone:  median {np.median(s)*100:5.2f}%  floor {s.min()*100:6.3f}%  heard d=0.1 {h.mean():.2f}")
for K, team in ((2, designs[1:3]), (3, designs[:3]), (4, designs)):
    S = np.array([res[d][0] for d in team]); H = np.array([res[d][1] for d in team])
    best = np.where(H, S, -1).max(0); ok = best >= 0
    print(f"  team of {K} ({', '.join(f'{d[0]:.2f}' for d in team)}): heights where some member hears {ok.mean():.2f}; best slack among the hearers: median {np.median(best[ok])*100:5.2f}%  floor {best[ok].min()*100:6.3f}%  (proof cost: shares add, at most x{K})")
    for j, d in enumerate(team):
        sj = S[j][H[j]]; print(f"      member {d[0]:.2f} alone, at heights where it hears: floor {sj.min()*100:6.3f}%  ({H[j].mean():.2f} of heights)")
