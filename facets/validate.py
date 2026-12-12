"""Check: prime-side facet room equals zero-side facet room below height 1,981.
Usage: python3 validate.py"""
import numpy as np
import pside, zside, design

rng = np.random.default_rng(11)
w = 1.0
for T0 in (300, 800, 1500, 1900):
    for _ in range(3):
        T = T0 + rng.uniform(0, 40)
        x = design.facet_count_plus_one(T, w, rng)
        a = pside.room(*pside.build(x, w, T))
        b = zside.room([(x, T)], w)
        print(f"T={T:7.1f} bumps {len(x)}: primes {a:.5f}  zeros {b:.5f}  rel diff {abs(a - b) / abs(b):.1e}", flush=True)
