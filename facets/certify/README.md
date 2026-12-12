# Certified facets

`certify.py` proves, in Arb ball arithmetic (python-flint), that Weil's form on a facet is positive
definite and gives a proved lower bound on its room. Everything comes from the primes via the explicit
formula; no zeros are used.

`certificates_17_1876.json` holds 300 certified facets: half-width 1, centres T = 20 + 2πi, windows
T ± π tiling heights 16.86 to 1,901.81, each with its bump positions and certified room. All 300 are
certified; the smallest certified room is 0.101 (centre 227.3), the median 0.993.

Reproduce: `python3 run.py 0 300 out.json` (about 76 minutes; needs `pip install python-flint`).

Stated, not re-proved: |Re ψ(1/4 + ir/2)| ≤ log r + 1 for r ≥ 10, used in the archimedean tail bound.
