"""The facet as an atom: along the closed-form weak direction, the pressure (nucleus, positive) against the prime part
split into shells by size of n: n <= sqrt T, sqrt T..T^0.75, T^0.75..T^0.9, T^0.9..e^reach (negative shells).
Median and spread over heights of each piece, and the net charge (room).
Usage: python3 shells.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
src = open('primealong.py').read().split("thetas = ")[0]
exec(src)
lT = math.log(Tlo); edges = [0, 0.5*lT, 0.75*lT, 0.9*lT, 99]
names = ["inner shell, n up to sqrt T", "second shell, sqrt T to T^0.75", "third shell, T^0.75 to T^0.9", "outer shell, T^0.9 to the reach"]
rows = []
for T in np.linspace(Tlo, Thi, NH):
    M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real
    tm = terms(v, T)/nv; p = tm.sum(); pi = (np.conj(v) @ M @ v).real/nv - p
    rows.append([pi] + [tm[(LN >= a) & (LN < b)].sum() for a, b in zip(edges[:-1], edges[1:])] + [pi + p])
R = np.array(rows)
print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, {n} bumps, reach {reach:.2f} (primes up to {math.exp(reach):.0f}); sqrt T = {math.sqrt(Tlo):.0f}")
for name, col in zip(["nucleus: pressure"] + names + ["net charge: room"], R.T):
    print(f"  {name:34s} mean {np.mean(col):+8.3f}   median {np.median(col):+8.3f}   spread (sd) {np.std(col):6.3f}   range {col.min():+7.3f} .. {col.max():+7.3f}")
