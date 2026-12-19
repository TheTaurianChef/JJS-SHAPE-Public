# Control: fake "primes" that only know the 6k+-1 rule. Each n = 6k+-1 is kept at random with probability 3/log n (the prime density there).
import json, numpy as np
from primes_hex_lib import counts, zprofile, TAB
rng = np.random.default_rng(4); N = 200_000_000
k = np.arange(2, N // 6 + 1, dtype=np.int64); c = np.sort(np.r_[6*k - 1, 6*k + 1]); c = c[c >= 11]
fp = c[rng.random(len(c)) < 3 / np.log(c)]
g = np.diff(fp); b = (g > np.log(fp[:-1])).astype(np.int8)
print(f"fake 6k+-1 primes: {len(b):,} gaps, share wide {b.mean():.3f}, neighbour corr {np.corrcoef(g[:-1]/np.log(fp[:-2]), g[1:]/np.log(fp[1:-1]))[0,1]:+.3f}")
fo, fmu, fz = zprofile(b, 20, rng)
# pure random (no 6 rule): every integer kept with probability 1/log n
rp = np.concatenate([(lambda a: a[rng.random(len(a)) < 1 / np.log(a)])(np.arange(max(11, lo), lo + 10_000_000, dtype=np.int64)) for lo in range(0, N, 10_000_000)]); del c, k; g2 = np.diff(rp); b2 = (g2 > np.log(rp[:-1])).astype(np.int8)
ro, rmu, rz = zprofile(b2, 20, rng)
P = json.load(open("primes_hex.json")); pz = np.array(P["pz"]); zz = np.array(P["zz"])
for nm, v in [("fake 6k+-1 primes", fz), ("pure random primes", rz)]:
    print(f"{nm}: profile correlation with real primes {np.corrcoef(v[1:], pz[1:])[0,1]:+.2f}, with zeros {np.corrcoef(v[1:], zz[1:])[0,1]:+.2f}, strongest |z| {np.abs(v[1:]).max():.0f}")
print("real primes strongest |z|", np.abs(pz[1:]).max().round())
# what's left after the 6 rule: real minus fake, per hexagram
json.dump(dict(fz=fz.tolist(), rz=rz.tolist()), open("fake6.json", "w"))
