"""Dip tail from the zeros (follow-up to otherhalf.py). Near a zero of order m, |zeta| ~ c |t - gamma|^m, so the time
with log|zeta| < -V is ~ 2 (e^-V / c)^(1/m): the dip tail falls like e^(-V/m). Slope 1 = all simple zeros, 1/2 = double.
For simple zeros the predicted tail is (1/W) sum_rho 2 e^-V / |Z'(gamma)|. Z' from the grid at each sign change."""
import json, math, numpy as np, mpmath as mp
mp.mp.dps = 15
T, W, dt = 10000.0, 200.0, 0.02
t = np.arange(T, T + W, dt)
Z = np.array([float(mp.siegelz(x)) for x in t]); lz = np.log(np.abs(Z) + 1e-300)
zc = np.nonzero(np.sign(Z[:-1]) != np.sign(Z[1:]))[0]
dZ = np.array([abs(float(mp.siegelz(t[i] - Z[i] * dt / (Z[i+1] - Z[i]), derivative=1))) for i in zc])
print(f"{len(zc)} zeros; |Z'| at zeros: median {np.median(dZ):.2f}, min {dZ.min():.3f}")
print(f"{'V':>3} {'truth':>9} {'predicted from zeros (simple)':>30} {'local slope':>12}")
prev = None; rows = []
for V in (2, 3, 4, 5, 6, 7, 8):
    tr = float(np.mean(lz < -V)); pr = float(np.sum(2 * math.exp(-V) / dZ) / W)
    sl = math.log(prev / tr) if prev and tr else float("nan"); prev = tr
    rows.append({"V": V, "truth": tr, "pred": pr, "slope": sl})
    print(f"{V:3d} {tr:9.2e} {pr:30.2e} {sl:12.2f}")
json.dump({"T": T, "zeros": len(zc), "rows": rows}, open("dipslope.json", "w"), indent=1)
