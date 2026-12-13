"""Bound minus the prime part, as a series of steps. Along the weak direction the bound is the pressure and
'bound - |prime push|' is the room. Its value at each valley floor (one per zero gap) is a step; step / pressure is the
precision a proof needs in that gap. Quantiles of the steps at heights 1000-1300 and 2500-2600, and how they scale.
Usage: python3 steps.py"""
import json, math, numpy as np
z = np.sort(np.array(json.load(open('../../visuals/zeros_400_4000.json')), float))
def floors(files, pressure):
    T, r = np.concatenate([np.load(f) for f in files], axis=1); o = np.argsort(T); T, r = T[o], r[o]
    zz = z[(z > T[0]) & (z < T[-1])]; out = []
    for a, b in zip(zz[:-1], zz[1:]):
        m = (T >= a) & (T < b)
        if m.sum() > 3: out.append(r[m].min())
    return np.array(out)/pressure, T.mean()
sets = [(floors(['roomtrace_1000_1100.npy', 'roomtrace_1100_1200.npy', 'roomtrace_1200_1300.npy'], 5.29), "1000-1300 (8 bumps)"),
        (floors(['roomtrace_2500_2600.npy'], 6.17), "2500-2600 (10 bumps)")]
qs = (0.5, 0.25, 0.1, 0.05, 0.01)
print(f"  {'heights':22s} {'steps':>5}   " + "  ".join(f"{int(q*100):>2d}% of steps below" for q in qs))
for (s, Tm), name in sets:
    print(f"  {name:22s} {len(s):5d}   " + "  ".join(f"{np.quantile(s, q)*100:15.4f}% " for q in qs))
(s1, T1), _ = sets[0]; (s2, T2), _ = sets[1]
for q in (0.5, 0.1):
    e = math.log(np.quantile(s2, q)/np.quantile(s1, q))/math.log(T2/T1)
    print(f"  the {int(q*100)}% step shrinks like T^{e:.2f} between heights {T1:.0f} and {T2:.0f}")
print("  how far beneath the bound a proof must be (relative precision needed, as 1 part in N):")
for (s, Tm), name in sets:
    print(f"    {name:22s} typical gap 1 in {1/np.median(s):6.0f};  to cover 90% of gaps 1 in {1/np.quantile(s, 0.1):6.0f};  99%: 1 in {1/np.quantile(s, 0.01):7.0f}")
