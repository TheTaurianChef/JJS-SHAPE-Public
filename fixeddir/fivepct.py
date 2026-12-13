"""The 5% lines: on a fine grid of heights, the wobble net's slack s(T) = 1 - Y(T) (worst knot's margin). Find the
stretches where s < 5%, and count the zero gaps between one dip and the next, and inside each dip.
Usage: python3 fivepct.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
import fixeddir as F
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); M, a, J = 16, 0.5, 9; n1 = F.n - 1; jj = np.arange(n1) - (n1 - 1)/2
def vec(ang):
    v = np.conj(np.poly(np.exp(1j*np.asarray(ang)))[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
rng = np.random.default_rng(5); S = 4000
th0 = rng.integers(0, M, S)*(Dl/M) - Dl/2; lev = (rng.integers(0, J, (S, n1)) - (J - 1)/2)*(2*a*Dl/(J - 1))
V = np.array([vec(t + jj*Dl + l) for t, l in zip(th0, lev)]); P = np.array(F.Ps); M0 = np.array(F.M0)
pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; pk = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real - pv
s = 1 - (-pv/pk).max(0); T = F.Ts; dT = T[1] - T[0]; gap = 2*math.pi/math.log(Tm/(2*math.pi))
z = F.gam_all[(F.gam_all >= T[0]) & (F.gam_all <= T[-1])]
for thr in (0.05, 0.02, 0.01):
    print(f'--- line at {thr*100:g}% ---')
    low = s < thr; edges = np.diff(low.astype(int)); starts = list(np.nonzero(edges == 1)[0] + 1); ends = list(np.nonzero(edges == -1)[0] + 1)
    if low[0]: starts = [0] + starts
    if low[-1]: ends = ends + [len(T)]
    dips = list(zip(starts, ends))
    if thr == 0.05: print(f"T in [{T[0]:g},{T[-1]:g}], step {dT:.3f}, {len(T)} heights, {len(z)} zeros, mean zero gap {gap:.3f}")
    print(f"  slack: median {np.median(s)*100:.2f}%, below {thr*100:g}% at {low.mean()*100:.1f}% of heights, in {len(dips)} separate dips")
    widths = [(T[e-1] - T[b] + dT)/gap for b, e in dips]
    between = [(T[dips[i+1][0]] - T[dips[i][1]-1])/gap for i in range(len(dips) - 1)]
    zin = [np.sum((z >= T[b]) & (z <= T[e-1])) for b, e in dips]
    zbt = [np.sum((z > T[dips[i][1]-1]) & (z < T[dips[i+1][0]])) for i in range(len(dips) - 1)]
    print(f"  width of a dip (in zero gaps): median {np.median(widths):.2f}, max {max(widths):.2f}; zeros inside a dip: median {np.median(zin):.0f}")
    print(f"  distance from one dip to the next (in zero gaps): median {np.median(between):.2f}, 10th-90th pct {np.percentile(between,10):.2f}-{np.percentile(between,90):.2f}")
    print(f"  zeros between consecutive dips: median {np.median(zbt) if zbt else 0:.0f}; counts {np.bincount(np.array(zbt, int)).tolist() if zbt else []} (index = number of zeros)")
    dz = np.array([np.min(np.abs(z - t)) for t in T])/gap
    print(f"  distance to the nearest zero (in gaps): inside dips median {np.median(dz[low]):.2f}, elsewhere {np.median(dz[~low]):.2f}")
