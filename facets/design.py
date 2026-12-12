"""Facet sizing and positions: Riemann-von Mangoldt count, alias score, designed gaps."""
import numpy as np


def NT(T):
    """Smooth Riemann-von Mangoldt count of zeros up to height T (RH-free)."""
    t = T / (2 * np.pi)
    return t * np.log(t) - t + 7 / 8


def count_in_window(T, w):
    return NT(T + np.pi / w) - NT(T - np.pi / w)


def alias(x, w):
    """Largest |sum_k e^{i tau x_k}| / n over shifts tau in [0.5 w, 2 pi / w]."""
    tau = np.linspace(0.5 * w, 2 * np.pi / w, 400)
    return np.max(np.abs(np.exp(1j * np.outer(tau, x)).sum(1))) / len(x)


def designed_positions(n, w, rng, lo=2.0, hi=2.6, tries=400):
    """n positions, gaps in [lo w, hi w], chosen to minimise the alias score."""
    best = None
    for _ in range(tries):
        x = np.concatenate([[0], np.cumsum(rng.uniform(lo * w, hi * w, n - 1))])
        s = alias(x, w)
        if best is None or s < best[0]:
            best = (s, x)
    return best[1]


def facet_count_plus_one(T, w, rng):
    """Facet with the (rounded) zero count plus one bump."""
    n = int(round(count_in_window(T, w))) + 1
    return designed_positions(n, w, rng)


def facet_one_surplus(T, n, rng):
    """Facet of n bumps with exactly n - 1 expected zeros: w = log(T/2pi)/(n-1)."""
    w = np.log(T / (2 * np.pi)) / (n - 1)
    return designed_positions(n, w, rng), w
