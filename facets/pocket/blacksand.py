"""Black sand: map the near misses (Chen pairs) that do not fit the cube-derivative twin formula.

D(p) = p^3 + 1 on primes, D(ab) = a D(b) + b D(a). On a 6-spoke middle m, D(m^2 - 1) = 2m^4 + 2m - 2 exactly
when m - 1, m + 1 are twin primes. A near miss: one side prime, the other a product of two primes a <= b.
Usage: python3 blacksand.py N [block]
"""
import sys, json, math
import numpy as np

N = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10**7
BLOCK = int(float(sys.argv[2])) if len(sys.argv) > 2 else 10**5

# smallest prime factor up to N + 2
M = N + 3
spf = np.zeros(M, dtype=np.uint32)
for p in range(2, int(M ** 0.5) + 1):
    if spf[p] == 0:
        s = spf[p * p::p]
        s[s == 0] = p
        spf[p * p::p] = s
idx = np.arange(M, dtype=np.uint32)
spf[spf == 0] = idx[spf == 0]
spf[0] = spf[1] = 0
isP = spf == idx
del idx

m = np.arange(6, N + 1, 6, dtype=np.int64)
lo, hi = m - 1, m + 1
Plo, Phi = isP[lo], isP[hi]
a_lo = spf[lo].astype(np.int64); b_lo = lo // np.maximum(a_lo, 1)
a_hi = spf[hi].astype(np.int64); b_hi = hi // np.maximum(a_hi, 1)
Slo = (~Plo) & isP[b_lo]
Shi = (~Phi) & isP[b_hi]

twin = Plo & Phi
nm_hi = Plo & Shi          # m - 1 prime, m + 1 = a b
nm_lo = Phi & Slo          # m + 1 prime, m - 1 = a b
near = nm_hi | nm_lo
a = np.where(nm_hi, a_hi, a_lo)   # smaller factor of the composite side
b = np.where(nm_hi, b_hi, b_lo)

# misfit ratio D(m^2 - 1) / (2m^4 + 2m - 2), in floats
mf = m.astype(np.float64)
def Dprime(p): return p ** 3 + 1.0
def Dsemi(x, y): return x * (y ** 3 + 1.0) + y * (x ** 3 + 1.0)
af, bf = a.astype(np.float64), b.astype(np.float64)
lof, hif = lo.astype(np.float64), hi.astype(np.float64)
# product rule on (m - 1)(m + 1): D = D(m-1)(m+1) + (m-1)D(m+1)
D_full = np.where(nm_hi, Dprime(lof) * hif + lof * Dsemi(af, bf), 0.0)
D_full = np.where(nm_lo, Dsemi(af, bf) * hif + lof * Dprime(hif), D_full)
target = 2 * mf ** 4 + 2 * mf - 2
ratio = D_full / target
pred = 0.5 * (1 + 1 / af ** 2 + 1 / bf ** 2)    # leading-order reading of the misfit
cube = np.cbrt(mf)
kind = np.full(m.shape, -1, dtype=np.int8)
kind[near & (a <= 13)] = 0                       # tiny: the wheel's own primes
kind[near & (a > 13) & (af <= cube)] = 1         # middle
kind[near & (af > cube)] = 2                     # balanced: both factors past the cube root
names = ["tiny", "middle", "balanced"]

out = {"N": N, "block": BLOCK, "twins": int(twin.sum()), "near_misses": int(near.sum())}
for k in range(3):
    out[names[k]] = int((kind == k).sum())
sel = near
out["misfit_ratio_min_max"] = [float(ratio[sel].min()), float(ratio[sel].max())]
out["misfit_reads_factor_max_abs_err"] = float(np.max(np.abs(ratio[sel] - pred[sel])))
for k in range(3):
    s = kind == k
    out["misfit_mean_" + names[k]] = float(ratio[s].mean())

# smallest factor of the near misses: top 10
vals, cnts = np.unique(a[near], return_counts=True)
order = np.argsort(-cnts)[:10]
out["top_small_factors"] = [[int(vals[i]), int(cnts[i])] for i in order]

# wheel map mod 210
r = (m % 210)
twin_spokes = sorted(set(r[twin].tolist()))
out["twin_spokes_mod210"] = len(twin_spokes)
for k in range(3):
    s = kind == k
    sp = set(r[s].tolist())
    out["spokes_" + names[k]] = len(sp)
    out["spokes_" + names[k] + "_shared_with_twins"] = len(sp & set(twin_spokes))
    out["share_" + names[k] + "_on_twin_spokes"] = float(np.isin(r[s], twin_spokes).mean())

# black-sand test: block residuals
nb = N // BLOCK
blk = (m // BLOCK)
keep = blk < nb
def counts(mask): return np.bincount(blk[keep & mask], minlength=nb)[:nb].astype(float)
primes_blk = np.bincount((np.nonzero(isP[:nb * BLOCK])[0] // BLOCK), minlength=nb)[:nb].astype(float)
series = {"twins": counts(twin), "tiny": counts(kind == 0), "middle": counts(kind == 1), "balanced": counts(kind == 2), "primes": primes_blk}
W = 10
def resid(x):
    sm = np.convolve(x, np.ones(2 * W + 1), mode="same") - x
    nrm = np.convolve(np.ones_like(x), np.ones(2 * W + 1), mode="same") - 1
    return x / (sm / nrm) - 1.0           # relative excess over the local level (own block excluded)
R = {k: resid(v)[W:-W] for k, v in series.items()}
def corr(x, y): return float(np.corrcoef(x, y)[0, 1])
def partial(x, y, z):
    rxy, rxz, ryz = corr(x, y), corr(x, z), corr(y, z)
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
rng = np.random.default_rng(1)
for k in ["tiny", "middle", "balanced"]:
    c = corr(R["twins"], R[k]); pc = partial(R["twins"], R[k], R["primes"])
    shifts = [corr(R["twins"], np.roll(R[k], s)) for s in rng.integers(30, len(R[k]) - 30, 400)]
    pshifts = [partial(R["twins"], np.roll(R[k], s), R["primes"]) for s in rng.integers(30, len(R[k]) - 30, 400)]
    out["block_corr_" + k] = {"corr": c, "chance_sd": float(np.std(shifts)), "z": c / float(np.std(shifts)),
                              "partial_given_primes": pc, "partial_chance_sd": float(np.std(pshifts)),
                              "partial_z": pc / float(np.std(pshifts))}
out["block_corr_twins_primes"] = corr(R["twins"], R["primes"])
out["blocks_used"] = len(R["twins"])
print(json.dumps(out, indent=1))
json.dump(out, open(f"experiments/blacksand_{N:.0e}.json".replace("+", ""), "w"), indent=1)
