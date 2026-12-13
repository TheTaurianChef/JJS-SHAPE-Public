"""Room along the closed-form weak direction on a fine grid; saves (T, room) to roomtrace_<lo>_<hi>.npy.
Usage: python3 roomtrace.py T_lo T_hi spacing heights"""
import sys, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open('primealong.py').read().split("thetas = ")[0])
Ts = np.linspace(Tlo, Thi, NH); r = []
for T in Ts:
    M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real; r.append((np.conj(v) @ M @ v).real/nv)
np.save(f'roomtrace_{int(Tlo)}_{int(Thi)}.npy', np.array([Ts, r]))
print("saved", len(Ts))
