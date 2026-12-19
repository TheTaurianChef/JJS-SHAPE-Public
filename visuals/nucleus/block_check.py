import numpy as np, json
from iching import hexa, NM
N = 200_000_000
sv = np.ones(N // 2, bool); sv[0] = False
for i in range(3, int(N**0.5) + 1, 2):
    if sv[i // 2]: sv[i*i // 2::i] = False
p = np.r_[2, 2 * np.nonzero(sv)[0] + 1].astype(np.int64); del sv
p = p[p >= 11]; g = np.diff(p); b = (g > np.log(p[:-1])).astype(np.int8)
TAB = np.array([hexa([(x >> i) & 1 for i in range(6)]) for x in range(64)]); ones = np.array([0] * 65)
for x in range(64): ones[TAB[x]] = bin(x).count("1")
code6 = lambda bb: sum(bb[i:len(bb) - 5 + i].astype(np.int64) << i for i in range(6))
R = []
for blk in np.array_split(b, 20):
    c = np.bincount(TAB[code6(blk)], minlength=65); q = blk.mean(); n = len(blk) - 5
    e = np.array([n * q ** ones[k] * (1 - q) ** (6 - ones[k]) if k else 1 for k in range(65)]); R.append(c / e)
R = np.array(R)  # ratio observed / independent expectation, per block
sv_ = json.load(open("survive.json"))["zeros"]; up = [d["k"] for d in sv_["up"]]; dn = [d["k"] for d in sv_["dn"]]
print("zeros' 13 favourites: favoured by primes in all 20 blocks?", {NM[k-1].split()[0]: int((R[:, k] > 1).sum()) for k in up})
print("zeros' 19 avoided: avoided by primes in all 20 blocks?", {NM[k-1].split()[0]: int((R[:, k] < 1).sum()) for k in dn})
for k in [15, 8, 16, 7, 23, 24, 10, 33, 1, 2]:
    print(f"  {NM[k-1]:22s} lines {[(x >> i) & 1 for x in range(64) if TAB[x] == k for i in range(6)]}: primes/chance per block {R[:, k].min():.3f}..{R[:, k].max():.3f}  (blocks above 1: {(R[:, k] > 1).sum()}/20)")
# does the primes' pattern fade as primes grow? strength = spread of ratios, first vs last block
print("strength (std of the 64 ratios) first block vs last block:", round(float(R[0, 1:].std()), 4), round(float(R[-1, 1:].std()), 4), "| block ranges p:", p[0], p[len(p) // 20], "...", p[-len(p) // 20], p[-1])
json.dump(dict(R=R.tolist()), open("block_check.json", "w"))
