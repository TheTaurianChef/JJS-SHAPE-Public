# Weil positivity on the primorial divisor shape

Code and data for the paper *Weil positivity on the primorial divisor shape: experiments, limits and open questions* by Jason Viera (December 2026).

The paper restricts Weil's quadratic form to test functions made of one bump at log d for each divisor d of a primorial N, and studies it numerically up to N = 223,092,870. Everything in its tables can be regenerated from the scripts here.

These are working research scripts, kept as they were run, not a polished library. Each one prints the numbers it was written to produce.

## Setup

```
pip install -r requirements.txt
cd fast
gcc -O3 -march=native -shared -fPIC -o libcore.so core.c
```

Run each script from inside its own folder (for example `cd weil && python3 semilocal.py`), because some scripts load their neighbours by relative path.

## Layout

| Folder | What it holds |
| --- | --- |
| `weil/` | Python builder for the Weil matrix on the shape (`fixedw.py`, with finer-grid copies for precision checks) and the experiments of the first round |
| `fast/` | C-accelerated builder (`core.c`, `fastbuild.py`) used for 9,699,690 and 223,092,870, and the later experiments |
| `experiments/` | Searches for an auxiliary object X (Lucas sequences, Chebyshev's binomial, determinants) and other side tests |
| `data/` | The first 1,500 nontrivial zeros of zeta (`zeros1500.npy`, computed with mpmath), used only for checks and planted-zero tests |
| `lean/` | Lean 4 files (Mathlib) for the small lemmas used along the way; build with `lake build` from `lean/` |

## Where each result comes from

| Paper section | Scripts |
| --- | --- |
| Method: cross-checks against the zeros | `weil/check.py`, `weil/mpcheck.py`, `weil/fixedw.py`, `fast/check.py` |
| Margins at fixed and shrinking widths, planted zeros | `weil/fixedw.py`, `weil/rates.py`, `weil/fakezero.py`, `weil/squares.py` |
| Flat-topped bumps, up to 223,092,870 | `weil/plateau.py`, `weil/bluntscale.py`, `weil/prec*.py`, `fast/nextprim.py`, `fast/prec9.py` |
| Why the margin goes to zero | `fast/why.py` |
| Ground state finds zeros; controls | `weil/groundstate.py`, `weil/compare.py`, `weil/mirror.py`, `weil/shapesearch.py` |
| Davenport–Heilbronn counterexample | `weil/dhzeros.py`, `weil/dhshape.py`, `weil/dhshape2.py` |
| Every prime is needed (semilocal tests, windows, shells, copies, layers) | `weil/semilocal*.py`, `weil/semiloc_space.py`, `weil/shell.py`, `weil/copies.py`, `weil/scaled.py`, `weil/layers.py`, `weil/lcmshape.py` |
| Lee–Yang test, ladder model, helix, blocks | `weil/leeyang.py`, `weil/companion.py`, `weil/helix*.py`, `weil/blocks.py`, `weil/weights.py`, `weil/mirrorsplit.py` |
| Candidates for X | `experiments/lucas2.py`, `experiments/cheb.py`, `experiments/gram.py`, `fast/gauss.py` |
| Reweighting (snake, wave, weakest combination) | `fast/snake.py`, `fast/wave.py`, `fast/wavecheck.py`, `fast/weakest.py` |
| Spectral engine, forcing, level count, growing and collapsed engines | `fast/particle*.py`, `fast/twist_particle.py`, `fast/engine.py`, `fast/zeroshift.py`, `fast/pendulum.py`, `fast/primependulum.py`, `fast/force.py`, `fast/count*.py`, `fast/grow.py`, `fast/collapse*.py` |
| Zero detectors (Turán/Talbot, filters, filter bank) | `fast/turan.py`, `fast/mollify.py`, `fast/filter2.py`, `fast/bank.py` |

## Notes on precision

Values below about 1e-7 are under the code's accuracy. Bump profiles blunter than cos¹ give unreliable results at N = 9,699,690 and above; see the paper's Method section.

## Credit and contact

Computations were carried out with Claude (Anthropic) as a research assistant. Corrections and pointers to prior work are welcome: jasonmvierasr@gmail.com.

Released under the MIT License.
