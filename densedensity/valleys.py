"""Find the valleys: local minima of the room r(T) along the closed-form weak direction on a fine grid.
For each valley floor: depth (room there), width (curvature fit: r ~ r0 + c (T - T0)^2 near the floor, width = sqrt(r0/c)),
position relative to the nearest zero and to the midpoint between zeros (in mean gaps), and the gap it sits in.
Also: valleys per zero gap, and how well depth is predicted by the local zero arrangement.
Usage: python3 valleys.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open('primealong.py').read().split("thetas = ")[0])
Ts = np.linspace(Tlo, Thi, NH); dT = Ts[1] - Ts[0]; gap = 2*math.pi/math.log(np.mean(Ts)/(2*math.pi))
r = []
for T in Ts:
    M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real; r.append((np.conj(v) @ M @ v).real/nv)
r = np.array(r); z = np.sort(gam_all)
idx = [i for i in range(2, len(r) - 2) if r[i] < r[i-1] and r[i] <= r[i+1]]
rows = []
for i in idx:
    c = np.polyfit(Ts[i-2:i+3] - Ts[i], r[i-2:i+3], 2)[0]; T0 = Ts[i]
    k = np.searchsorted(z, T0); g = (z[k] - z[k-1])/gap; dzero = min(T0 - z[k-1], z[k] - T0)/gap
    pos = (T0 - z[k-1])/(z[k] - z[k-1])                         # 0 = at the zero below, 0.5 = midpoint, 1 = zero above
    rows.append((T0, r[i], math.sqrt(max(r[i], 1e-12)/c)/gap if c > 0 else np.nan, g, dzero, pos))
R = np.array(rows)
print(f"T in [{Tlo:g},{Thi:g}], step {dT:.3f}, {len(Ts)} heights, mean zero gap {gap:.3f}; room median {np.median(r):.4f}, min {r.min():.5f}")
print(f"  {len(R)} valleys = {len(R)/((Thi - Tlo)/gap):.2f} per zero gap")
print(f"  valley depth (room at the floor): median {np.median(R[:,1]):.4f}, 10th pct {np.percentile(R[:,1],10):.4f}, min {R[:,1].min():.5f}")
print(f"  valley width (zero gaps): median {np.nanmedian(R[:,2]):.3f}")
print(f"  where the floor sits inside its zero gap (0 = at a zero, 0.5 = midway): median {np.median(np.minimum(R[:,5], 1 - R[:,5])):.2f};"
      f" share within 0.1 of a zero {np.mean(np.minimum(R[:,5], 1 - R[:,5]) < 0.1)*100:.0f}%, within 0.1 of the midpoint {np.mean(np.abs(R[:,5] - 0.5) < 0.1)*100:.0f}%")
from scipy.stats import spearmanr
print(f"  depth vs size of the gap it sits in: Spearman {spearmanr(R[:,1], R[:,3]).correlation:+.2f};  vs distance to nearest zero: {spearmanr(R[:,1], R[:,4]).correlation:+.2f}")
deep = R[:,1] <= np.percentile(R[:,1], 20)
print(f"  deepest fifth of valleys: gap they sit in median {np.median(R[deep,3]):.2f} (others {np.median(R[~deep,3]):.2f}); position from nearest zero {np.median(np.minimum(R[deep,5],1-R[deep,5])):.2f} (others {np.median(np.minimum(R[~deep,5],1-R[~deep,5])):.2f})")
hist = np.histogram(np.minimum(R[:,5], 1 - R[:,5]), bins=5, range=(0, 0.5))[0]
print(f"  floors by position (distance from nearest zero, fifths of a half-gap 0-0.1 ... 0.4-0.5): {hist.tolist()}")
