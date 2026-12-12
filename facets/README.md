# The facet method

Code for the sections "The facet method" and the 11–12 December experiments in *The Origin Argument*.

A **facet** is a small piece of Weil's test built to listen at one height T: n bumps on the log scale, each
`cos²(π(u − x_k)/2w) · cos(T(u − x_k))`, with n set by the Riemann–von Mangoldt count of zeros in the
window T ± π/w, plus one. Its **room** is the smallest eigenvalue of Weil's form on the bumps against their Gram matrix.

| File | What it does |
| --- | --- |
| `pside.py` | Prime-side Weil form for one facet (explicit formula, no zeros), exact at any height |
| `zside.py` | Zero-side form for one or several facets, from `../data/zeros1500.npy`, with planted zeros |
| `design.py` | Zero count N(T), window count, alias score, designed positions |
| `validate.py` | Prime side against zero side below height 1,981 (agree to within 0.04%) |
| `floor.py` | Weakest and median facet room per height band, primes only |
| `collapse.py` | Exactly one surplus bump: room against height and bump count |
| `tiling.py` | Fragmented-facet tiling: tiled room, weakest facet, hearing planted zeros |

Run from inside this folder, for example `python3 validate.py` or `python3 floor.py 1000,3000 5`.
Heights near 10,000 need prime powers up to about 7 × 10⁷ and a few GB of memory.

What has been measured, and what is and is not claimed, is in the document. In short: the room is
supported by measurement up to height 10,060 and appears to follow one height-independent distribution;
a floor for it (the facet floor conjecture) is not proved.

## Further folders

- `certify/`: rigorous ball-arithmetic certificates (300 facets, heights 16.86 to 1,901.81).
- `experiments/`: the scripts behind each section of the paper, with a table in its README.
