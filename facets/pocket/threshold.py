# Parity as a value: how big must the minus pile be guaranteed to be? (Jason Viera Sr., 29 Dec 2026)
import numpy as np, numba
src = open("experiments/steer.py").read().split("N = 10**7")[0]; exec(src.replace("cache=True", "cache=False"))
@numba.njit
def steerk(N, D, mu, k):
    w = np.zeros(N + 3); L = np.log(D)
    for d in range(1, D + 1):
        if mu[d] != 0:
            c = mu[d] * (np.log(D / d) / L) ** k
            for m in range(d, N + 3, d): w[m] += c
    return w
for N in (10**7, 10**8):
    spf, mu, om = basics(N + 2); z = round(N ** 0.117); D = int(round(N ** 0.5))
    rough = spf > z; rough[:2] = False; s = rough[3:N + 1] & rough[5:N + 3]
    tw_mask = s & (om[3:N + 1] == 1) & (om[5:N + 3] == 1)
    print(f"N = {N:.0e}, roughness: no factor <= {z}")
    print(f"{'k':>5s} {'twins':>9s} {'T':>10s} {'A (plus)':>10s} {'M (minus)':>10s} {'F0':>6s} {'F1':>6s} {'M needed at F=2':>16s}")
    for k in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        w = steerk(N, D, mu, k); prod = w[3:N + 1] * w[5:N + 3]; j = s & ~tw_mask
        tw = prod[tw_mask].sum(); A = prod[j & (prod > 0)].sum(); M = -prod[j & (prod < 0)].sum(); T = tw + A - M
        need = 2 * A - T
        print(f"{k:5.2f} {tw:9.0f} {T:10.0f} {A:10.0f} {M:10.0f} {T/A:6.2f} {(T+M)/A:6.2f} {need/M*100 if need > 0 else 0:15.0f}%", flush=True)
