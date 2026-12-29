# Heath-Brown's road in our own numbers: how close do real characters come to a Siegel zero? (Jason Viera Sr., 29 Dec 2026)
import numpy as np, numba, math
DMAX = 10**6
@numba.njit
def classnumbers(DMAX):
    h = np.zeros(DMAX + 1, np.int64)
    amax = int(math.sqrt(DMAX / 3)) + 1
    for a in range(1, amax + 1):
        for b in range(-a + 1, a + 1):
            c = a
            while True:
                D = 4 * a * c - b * b
                if D > DMAX: break
                if D > 0 and not (b < 0 and a == c):
                    g = a
                    x, y = g, abs(b)
                    while y: x, y = y, x % y
                    x2, y2 = x, c
                    while y2: x2, y2 = y2, x2 % y2
                    if x2 == 1: h[D] += 1
                c += 1
    return h
@numba.njit
def fundamental(D):
    if D % 4 == 3:
        f = 2
        while f * f <= D:
            if D % (f * f) == 0: return False
            f += 1
        return True
    if D % 4 == 0:
        m = D // 4
        if m % 4 not in (1, 2): return False
        f = 2
        while f * f <= m:
            if m % (f * f) == 0: return False
            f += 1
        return True
    return False
h = classnumbers(DMAX)
Ds = np.array([D for D in range(5, DMAX + 1) if fundamental(D)])
L1 = np.pi * h[Ds] / np.sqrt(Ds)
order = np.argsort(L1 * np.log(Ds))
print(f"imaginary quadratic fields, discriminant -D, D <= {DMAX}: {len(Ds)}")
print("closest to a Siegel zero (smallest L(1,chi); a Siegel zero would make L(1,chi) much smaller than 1/log D):")
for i in order[:10]:
    print(f"   D = {Ds[i]:7d}  class number {h[Ds[i]]:5d}  L(1,chi) = {L1[i]:.4f}   L(1,chi) * log D = {L1[i]*np.log(Ds[i]):.3f}")
print(f"smallest L(1,chi) * log D overall: {L1[order[0]]*np.log(Ds[order[0]]):.3f};  median L(1,chi): {np.median(L1):.3f}")
np.save("experiments/siegel_L1.npy", np.c_[Ds, h[Ds], L1])
