"""Fragmented-facet tiling (zero side): tiled room vs weakest facet, and hearing.
Usage: python3 tiling.py 1400 16        (first height, number of facets)"""
import sys
import numpy as np
import zside, design

T0 = float(sys.argv[1]) if len(sys.argv) > 1 else 1400.0
nt = int(sys.argv[2]) if len(sys.argv) > 2 else 8
w = 1.0; B = np.pi / w
rng = np.random.default_rng(1)
cents = [T0 + 2 * B * i for i in range(nt)]
facets, x0 = [], 0.0
for T in cents:
    n = int(round(design.count_in_window(T, w))) + 1
    x = x0 + design.designed_positions(n, w, rng)
    facets.append((x, T)); x0 = x[-1] + rng.uniform(2 * w, 2.6 * w)
weakest = min(zside.room([f], w) for f in facets)
tiled = zside.room(facets, w)
js = [int(np.argmin(np.abs(zside.Z - T))) for T in cents]
dcs = [zside.delta_crit(facets, w, j, hi=0.3) for j in js]
heard = [d for d in dcs if d is not None]
print(f"{nt} facets from {T0:.0f}: tiled room {tiled:.3e}, weakest facet {weakest:.3e}, "
      f"heard {len(heard)}/{nt}, closest delta {min(heard):.3f}")
