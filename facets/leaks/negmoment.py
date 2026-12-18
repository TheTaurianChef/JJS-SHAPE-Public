"""Negative moments of zeta on the line: M(delta) = (1/W) int |zeta(1/2+it)|^(-delta) dt over [T, T+W].
A zero of order m on the line makes |zeta|^(-delta) ~ |t-gamma|^(-m delta): integrable iff m delta < 1.
So M(delta) finite for some delta in (1/2, 1)  <=>  every zero on the line in the window is simple.
Grid estimate + exact singular correction near each zero: int_{|u|<h} (|Z'| |u|)^(-delta) du = 2 h^(1-delta) / ((1-delta)|Z'|^delta).
Random-matrix prediction (Hughes-Keating-O'Connell type): M(delta) ~ c(delta) (log T)^(delta^2/4)."""
import sys, math, numpy as np, mpmath as mp
mp.mp.dps = 15
T, W, dt = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
t = np.arange(T, T + W, dt); Z = np.array([float(mp.siegelz(x)) for x in t])
zc = np.nonzero(np.sign(Z[:-1]) != np.sign(Z[1:]))[0]
dZ = np.abs((Z[zc + 1] - Z[zc]) / dt)
h = 2 * dt
print(f"T={T:g}: {len(zc)} zeros, log T = {math.log(T):.2f}")
print(f"{'delta':>6} {'M(delta)':>10} {'(log T)^(d^2/4)':>16} {'ratio c(delta)':>15}")
for d in (0.25, 0.5, 0.75, 0.9, 0.95):
    keep = np.ones(len(t), bool)
    for i in zc: keep[max(0, i - 1):i + 3] = False   # drop points within ~2 dt of each zero
    reg = np.sum(np.abs(Z[keep]) ** -d) * dt
    sing = np.sum(2 * h ** (1 - d) / ((1 - d) * dZ ** d))
    M = (reg + sing) / W; L = math.log(T) ** (d * d / 4)
    print(f"{d:6.2f} {M:10.3f} {L:16.3f} {M / L:15.3f}")
