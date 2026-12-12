"""Exactly one surplus bump: room against height and bump count, primes only.
Usage: python3 collapse.py 6,8 300,1000,3000 8"""
import sys
import numpy as np
import pside, design

ns = [int(v) for v in sys.argv[1].split(',')] if len(sys.argv) > 1 else [6]
heights = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else [300, 1000]
per = int(sys.argv[3]) if len(sys.argv) > 3 else 4
rng = np.random.default_rng(3)
for n in ns:
    for T0 in heights:
        rooms = []
        for _ in range(per):
            T = T0 + rng.uniform(0, 40)
            x, w = design.facet_one_surplus(T, n, rng)
            rooms.append(pside.room(*pside.build(x, w, T)))
        R = np.array(rooms)
        print(f"n={n} T~{T0}: w={w:.3f} | weakest {R.min():.3f} median {np.median(R):.3f}", flush=True)
