"""The rain test: follow the weakest direction downhill as the height T moves, and measure its velocity.
 1. velocity: angle between weakest directions at T and T + dT (Gram inner product), per unit of T, on a fine grid;
    where it is fast (relative to the nearby zeros and the midpoints between them)
 2. how long the path stays put: the height span over which the direction keeps overlap 0.99 / 0.9 with its start
 3. what the speed costs: freeze the direction at a centre height, and give the Montgomery-Vaughan share along it over
    an interval of length h around the centre (pressure min over the interval); h = 500, 50, 5, 1
Usage: python3 rain.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
K0 = F.K0; dT = 0.02; Tc0 = 1200.0; Ts = np.arange(Tc0, Tc0 + 20, dT)
def weak(T): w, V = la.eigh(F.form(T, 0), K0); return V[:, 0], w[0]
ov = lambda u, v: min(1.0, abs(np.conj(u) @ K0 @ v)/math.sqrt((np.conj(u) @ K0 @ u).real*(np.conj(v) @ K0 @ v).real))
vs = [weak(T)[0] for T in Ts]
spd = np.array([math.acos(ov(vs[i], vs[i+1]))/dT for i in range(len(Ts) - 1)]); Tm = Ts[:-1] + dT/2
g = F.gam_all[(F.gam_all > Tc0 - 50) & (F.gam_all < Tc0 + 70)]; mids = (g[1:] + g[:-1])/2
dz = np.array([np.min(np.abs(g - t)) for t in Tm]); dm = np.array([np.min(np.abs(mids - t)) for t in Tm])
gap = np.mean(np.diff(g))
print(f"1. velocity of the weakest direction, T in [{Tc0:g},{Tc0+20:g}] step {dT}: median {np.median(spd):.2f} rad per unit T, max {spd.max():.1f}; mean zero gap {gap:.2f}")
print(f"   turns through {np.sum(spd)*dT:.1f} rad in 20 units of height (about {np.sum(spd)*dT/20*gap:.1f} rad per zero gap)")
for lo, hi in ((0, .1), (.1, .25), (.25, .6)):
    s = (dm/gap >= lo) & (dm/gap < hi); print(f"   distance to the nearest midpoint between zeros in [{lo},{hi}) gaps: mean speed {spd[s].mean():.2f}  ({s.mean()*100:.0f}% of heights)")
st = {0.99: [], 0.9: []}
for i in range(0, len(Ts), 25):
    for thr in st:
        j = i
        while j + 1 < len(Ts) and ov(vs[i], vs[j + 1]) >= thr: j += 1
        st[thr].append((j - i)*dT)
print(f"2. path stays within overlap 0.99 for a median {np.median(st[0.99]):.2f} units of T, within 0.9 for {np.median(st[0.9]):.2f} (mean zero gap {gap:.2f})")
f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
print("3. freeze the direction at a centre height; Montgomery-Vaughan share along it over an interval of length h")
rng = np.random.default_rng(2); centres = rng.uniform(1100, 1400, 12)
for h in (500, 50, 5, 1):
    shares = []
    for c in centres:
        v, _ = weak(c); nv = (np.conj(v) @ K0 @ v).real
        an = np.einsum('k,kln,l->n', np.conj(v), F.A, v)/nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v)/nv
        cc = np.concatenate([F.WT*an, F.WT*bn]); mv = np.sum(np.abs(cc[o])**2*(1 + 3*math.pi/(h*dd)))
        grid = np.linspace(c - h/2, c + h/2, 41 if h > 5 else 21)
        pi = min((np.conj(v) @ (F.form(T, 0) - F.Pd(T)) @ v).real/nv for T in grid)
        shares.append(mv/pi**2)
    print(f"   h = {h:4d}: share median {np.median(shares):10.2f}  (needs < 1)")
