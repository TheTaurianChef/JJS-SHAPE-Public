# Certified facets

`certify.py` proves, in Arb ball arithmetic (python-flint), that Weil's form on a facet is positive
definite and gives a proved lower bound on its room. Everything comes from the primes via the explicit
formula; no zeros are used.

`certificates_17_1902.json` holds 300 certified facets: half-width 1, centres T = 20 + 2πi, windows
T ± π tiling heights 16.86 to 1,901.81, each with its bump positions and certified room. All 300 are
certified; the smallest certified room is 0.101 (centre 227.3), the median 0.993.

Reproduce: `python3 run.py 0 300 out.json` (about 76 minutes; needs `pip install python-flint`).

The archimedean tail bound uses |Re ψ(1/4 + ir/2)| ≤ log r + 1 for r ≥ 10. It follows from the lemma 0 ≤ Re ψ(1/4 + ir/2) ≤ log r (r ≥ 10), proved in the paper from Binet's second formula: |ψ(z) − log z + 1/(2z)| ≤ 2 ∫ t dt / (|t² + z²| (e^{2πt} − 1)) ≤ 1/(24 Re z · |Im z|), because |t² + z²| ≥ |Im(t² + z²)| = 2 Re z · |Im z| and ∫ t/(e^{2πt} − 1) dt = 1/24.
