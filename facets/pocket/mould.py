# The mould: a premise on the pair pieces, and the loosest one that still forces twins. (Jason Viera Sr., 29 Dec 2026)
import numpy as np, sys
src = open("experiments/steer.py").read().split("N = 10**7")[0]; exec(src.replace("cache=True", "cache=False"))
for N in (10**7, 10**8):
    spf, mu, om = basics(N + 2); z = round(N ** (1/3))
    D = int(round(N ** 0.5)); w = steer(N, D, mu)
    rough = spf > z; rough[:2] = False
    a, b = om[3:N + 1], om[5:N + 3]; ra, rb = rough[3:N + 1], rough[5:N + 3]
    prod = w[3:N + 1] * w[5:N + 3]; s = ra & rb
    T = prod[s].sum(); tw = prod[s & (a == 1) & (b == 1)].sum()
    pieces = {"(prime, pair)": prod[s & (a == 1) & (b == 2)].sum(), "(pair, prime)": prod[s & (a == 2) & (b == 1)].sum(),
              "(pair, pair)": prod[s & (a == 2) & (b == 2)].sum()}
    junk = sum(pieces.values()); Fstar = T / junk
    print(f"N = {N:.0e} (cube root {z}): steered total {T:.0f} = twins {tw:.0f} + " + " + ".join(f"{k} {v:.0f}" for k, v in pieces.items()))
    print(f"   pair pieces = {junk/T*100:.1f}% of the total.  Loosest premise that still forces twins: F* = {Fstar:.3f}")
    print(f"   i.e. twins > 0 as long as the pair pieces never exceed {Fstar:.2f} x their true size (margin {100*(Fstar-1):.0f}%)")
