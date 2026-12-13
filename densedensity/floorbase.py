"""Floor as the base: next floor = this floor + a*(next gap) + b*F_k + c, with
 F_k = sum_{p <= N} (p - g_p) sqrt(p) cos(T_k log p) w(log p)   (Jason's weight, x = the prime)
 F'_k = same with (p - g_p) / sqrt(p)                             (critical-line scaling)
T_k = middle of gap k, N = T^0.9, w = the facet's taper. Fitted on half the gaps, scored (R^2) on the other half, for the
next floor's log depth and for its change from the previous floor.
Usage: python3 floorbase.py"""
import math, numpy as np
exec(open('transfer2.py').read().split("mid = (z[K]")[0])
mid = (z[K] + z[K + 1])/2
def F(T, power):
    N = T**0.9; m = ps <= N; x = ps[m].astype(float); wgt = (x - gp[m])*x**power
    return np.sum(wgt*np.cos(T*np.log(x))*np.cos(np.pi*np.log(x)/(2*math.log(N)))**2)
prev = np.array([D[i-1] if i > 0 and K[i-1] == K[i] - 1 else np.nan for i in range(len(D))])
gk = g[K]; ok = ~np.isnan(prev); tr, te = ok & blk, ok & ~blk
def fit(cols, target):
    A = np.column_stack(cols + [np.ones(len(D))]); c = np.linalg.lstsq(A[tr], target[tr], rcond=None)[0]; p = A[te] @ c
    return 1 - np.mean((target[te] - p)**2)/np.var(target[te])
Fj = np.array([F(t, 0.5) for t in mid]); Fc = np.array([F(t, -0.5) for t in mid])
print(f"{ok.sum()} gaps; Jason's term spans {np.abs(Fj).max():.3g} (typical {np.median(np.abs(Fj)):.3g}); critical-scaled {np.median(np.abs(Fc)):.3g}")
print(f"  {'recipe':52s} {'R2 next floor':>14} {'R2 change':>10}")
for name, cols in (("floor + gap", [prev, gk]), ("floor + gap + Jason's prime term (p - g) sqrt p", [prev, gk, Fj]),
                   ("floor + gap + critical-scaled term (p - g)/sqrt p", [prev, gk, Fc]), ("floor + gap + both", [prev, gk, Fj, Fc])):
    print(f"  {name:52s} {fit(cols, D):14.2f} {fit(cols, D - np.nan_to_num(prev)):10.2f}")
print(f"  correlation of Jason's term with the change in floor depth: {np.corrcoef(Fj[ok], (D - prev)[ok])[0,1]:+.2f}; critical-scaled: {np.corrcoef(Fc[ok], (D - prev)[ok])[0,1]:+.2f}")
