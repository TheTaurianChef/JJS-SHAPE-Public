"""Measure the part that is not static. Along the closed-form weak direction (frame-independent Rayleigh quotients):
pressure pi(T), prime part p(T), room r(T) = pi + p, on a fine grid. For each: change per zero gap, memory (lag where
the autocorrelation falls to 1/2, in zero gaps), and the steps at the heights where the set of nearest zeros changes
(midpoints between zeros) against the smooth change elsewhere.
Usage: python3 nonstatic.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open('primealong.py').read().split("thetas = ")[0])
Ts = np.linspace(Tlo, Thi, NH); dT = Ts[1] - Ts[0]; gap = 2*math.pi/math.log(np.mean(Ts)/(2*math.pi)); rows = []
for T in Ts:
    M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real; p = terms(v, T).sum()/nv; r = (np.conj(v) @ M @ v).real/nv
    rows.append([r - p, p, r])
R = np.array(rows); z = gam_all[(gam_all > Tlo - 20) & (gam_all < Thi + 20)]; mids = (z[1:] + z[:-1])/2
step = np.abs(np.diff(R, axis=0)); tm = (Ts[1:] + Ts[:-1])/2
atmid = np.array([np.any((mids >= Ts[i]) & (mids < Ts[i+1])) for i in range(len(Ts) - 1)])
def memory(x):
    x = x - x.mean(); ac = np.correlate(x, x, 'full')[len(x)-1:]; ac /= ac[0]; k = np.argmax(ac < 0.5); return k*dT/gap
print(f"T in [{Tlo:g},{Thi:g}], step {dT:.3f}, {len(Ts)} heights, mean zero gap {gap:.3f}; average room {R[:,2].mean():.4f}")
for name, j in (("pressure (static part)", 0), ("prime part", 1), ("room", 2)):
    perg = step[:, j].sum()/((Ts[-1] - Ts[0])/gap)
    print(f"  {name:24s} sd {R[:,j].std():.4f}   change per zero gap {perg:.4f}   memory {memory(R[:,j]):.2f} gaps"
          f"   step at a zero-set change {np.median(step[atmid, j]):.4f} vs elsewhere {np.median(step[~atmid, j]):.4f}")
print(f"  share of the prime part's total change that happens at zero-set changes: {step[atmid,1].sum()/step[:,1].sum()*100:.0f}% (they are {atmid.mean()*100:.1f}% of the steps)")
