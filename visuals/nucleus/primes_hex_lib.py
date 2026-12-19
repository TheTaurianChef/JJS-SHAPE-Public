import numpy as np
from iching import hexa
TAB = np.array([hexa([(x >> i) & 1 for i in range(6)]) for x in range(64)])
W = 1 << np.arange(6)
def counts(bb):
    n = len(bb) - 5; code = sum(bb[i:i+n].astype(np.int64) << i for i in range(6))
    return np.bincount(TAB[code], minlength=65)
def zprofile(bb, R, rng):
    obs = counts(bb); sh = np.array([counts(rng.permutation(bb)) for _ in range(R)])
    return obs, sh.mean(0), (obs - sh.mean(0)) / (sh.std(0) + 1e-9)
def per_offset_ok(bb, mu, sign):  # above (below) chance at each of the 6 starting points?
    n = (len(bb) - 6) // 6 * 6; ok = np.ones(65, bool)
    for o in range(6):
        code = (bb[o:o+n].reshape(-1, 6).astype(np.int64) * W).sum(1); c = np.bincount(TAB[code], minlength=65) * (len(bb) - 5) / (n // 6)
        ok &= (c > mu) if sign > 0 else (c < mu)
    return ok
