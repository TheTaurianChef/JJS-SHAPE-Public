"""Facet floor from the primes only: weakest and median room per height band.
Usage: python3 floor.py 1000,3000,5000,10000 20      (bands, facets per band)
Facets at height 10,000 need prime powers up to about 7e7 (a few GB of RAM)."""
import sys
import numpy as np
import pside, design

bands = [int(v) for v in sys.argv[1].split(',')] if len(sys.argv) > 1 else [1000, 3000]
per = int(sys.argv[2]) if len(sys.argv) > 2 else 5
rng = np.random.default_rng(11)
w = 1.0
for T0 in bands:
    rooms = []
    for _ in range(per):
        T = T0 + rng.uniform(0, 60)
        x = design.facet_count_plus_one(T, w, rng)
        rooms.append(pside.room(*pside.build(x, w, T)))
    R = np.array(rooms)
    print(f"heights {T0}-{T0 + 60}: bumps {len(x)} | weakest {R.min():.3f} | median {np.median(R):.3f}", flush=True)
