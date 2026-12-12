# Experiments behind the paper

Run each script from anywhere with `python3 <script>`; paths are relative to this folder. Zero-side
scripts use `../../data/zeros1500.npy` through `../zside.py`.

| Script | Paper section | What it does |
| --- | --- | --- |
| `refocus.py` | 3 | Re-aimed facets: reach L against the hearing threshold (the reach rule δ × L ≈ 1) |
| `silent.py` | 4 | Where a facet's room comes from: in-window, edge and far zeros; prime-side split |
| `joint.py` | 4 | Room = squared smallest singular value of the zeros × bumps matrix |
| `polygon.py` | 4 | Room against the shape of the local zero "polygon" |
| `gue.py`, `gue_big.py`, `design_pool.py` | 4 | Real vs random-matrix vs Poisson zeros near each facet; 60,000-facet tail |
| `magnet.py` | 6 | Prime-built local fluctuation vs certified room, primes up to √T, T, T^1.5, T² |
| `ingham.py` | 6 | Smoothed (Ingham) room vs room at the real zeros |
| `discrep.py` | 6 | The integration-by-parts discrepancy bound and the real swing of N − N̄ |
| `hecke.py` | 6 | Weil's form for Gaussian Hecke L-functions from the Gaussian primes |
| `lzeros.py`, `refine.py`, `lchi4_zeros40.npy` | 6 | Zeros of L(s, χ₋₄) from its completed function, refined at 40 digits |
| `check0.py` | 6 | Angle-zero check: Gaussian builder against ζ and L(s, χ₋₄) zeros (agrees to 1e-11) |
| `lift_stack.py`, `lift_twist.py` | 6 | Symmetric-power lift stacked over primes; the Gaussian twist of the split primes |

The δ² identity of Section 3 is checked by `../zside.py` (planted zeros) together with `../pside.py`.
