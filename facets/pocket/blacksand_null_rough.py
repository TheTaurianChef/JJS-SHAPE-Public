"""Null for the black-sand block correlation: keep every side's type (prime / semiprime-with-factor-class / other),
but shuffle which upper side is paired with which lower side inside each block. Twins and near misses are then rebuilt.
If the real negative correlation is just 'twins and near misses compete for the same primes', the shuffles show it too."""
import sys, json, math
import numpy as np
N = int(float(sys.argv[1])); BLOCK = int(float(sys.argv[2])); NSH = int(sys.argv[3]) if len(sys.argv) > 3 else 40
M = N + 3
spf = np.zeros(M, dtype=np.uint32)
for p in range(2, int(M ** 0.5) + 1):
    if spf[p] == 0:
        s = spf[p * p::p]; s[s == 0] = p; spf[p * p::p] = s
idx = np.arange(M, dtype=np.uint32); spf[spf == 0] = idx[spf == 0]; spf[0] = spf[1] = 0
isP = spf == idx; del idx
m = np.arange(6, N + 1, 6, dtype=np.int64)
def side_type(x):
    a = spf[x].astype(np.int64); b = x // np.maximum(a, 1)
    t = np.full(x.shape, 9, dtype=np.int8)          # other
    t[isP[x]] = 0                                    # prime
    semi = (~isP[x]) & isP[b]
    cube = np.cbrt(m.astype(float))
    t[semi & (a <= 13)] = 1; t[semi & (a > 13) & (a <= cube)] = 2; t[semi & (a > cube)] = 3
    return t
tl, th = side_type(m - 1), side_type(m + 1)
nb = N // BLOCK; blk = m // BLOCK; keep = blk < nb
tl, th, blk = tl[keep], th[keep], blk[keep]
W30 = 30030
mk = m[keep]
rl = np.gcd(mk - 1, W30) == 1; rh = np.gcd(mk + 1, W30) == 1
grp = (rl.astype(np.int8) * 2 + rh.astype(np.int8))   # shuffle only among pairs with the same roughness to 2..13
primes_blk = np.bincount(np.nonzero(isP[:nb * BLOCK])[0] // BLOCK, minlength=nb)[:nb].astype(float)
W = 10
def resid(x):
    sm = np.convolve(x, np.ones(2*W+1), mode="same") - x
    nrm = np.convolve(np.ones_like(x), np.ones(2*W+1), mode="same") - 1
    return (x / (sm / nrm) - 1.0)[W:-W]
def corr(x, y): return float(np.corrcoef(x, y)[0, 1])
def partial(x, y, z):
    rxy, rxz, ryz = corr(x, y), corr(x, z), corr(y, z)
    return (rxy - rxz*ryz) / math.sqrt((1 - rxz**2) * (1 - ryz**2))
Rp = resid(primes_blk)
def stats(tl, th):
    twin = (tl == 0) & (th == 0)
    res = {}
    Rt = resid(np.bincount(blk[twin], minlength=nb)[:nb].astype(float))
    for k, nm in [(1, "tiny"), (2, "middle"), (3, "balanced")]:
        near = ((tl == 0) & (th == k)) | ((th == 0) & (tl == k))
        Rk = resid(np.bincount(blk[near], minlength=nb)[:nb].astype(float))
        res[nm] = (corr(Rt, Rk), partial(Rt, Rk, Rp))
    return res
real = stats(tl, th)
rng = np.random.default_rng(7)
order = np.argsort(blk, kind="stable"); starts = np.searchsorted(blk[order], np.arange(nb + 1))
sh = {k: [] for k in real}
for _ in range(NSH):
    th2 = th.copy()
    for i in range(nb):
        seg = order[starts[i]:starts[i+1]]
        g = grp[seg]
        for gv in (0, 1, 2, 3):
            sub = seg[g == gv]
            th2[sub] = th[rng.permutation(sub)]
    s = stats(tl, th2)
    for k in s: sh[k].append(s[k])
out = {"N": N, "block": BLOCK, "shuffles": NSH}
for k in real:
    arr = np.array(sh[k])
    out[k] = {"real_corr": real[k][0], "shuffled_corr_mean": float(arr[:,0].mean()), "shuffled_sd": float(arr[:,0].std()),
              "z_vs_shuffle": (real[k][0] - arr[:,0].mean()) / arr[:,0].std(),
              "real_partial": real[k][1], "shuffled_partial_mean": float(arr[:,1].mean()), "partial_sd": float(arr[:,1].std()),
              "partial_z_vs_shuffle": (real[k][1] - arr[:,1].mean()) / arr[:,1].std()}
print(json.dumps(out, indent=1))
json.dump(out, open(f"experiments/blacksand_null_rough_{N:.0e}.json".replace("+", ""), "w"), indent=1)
