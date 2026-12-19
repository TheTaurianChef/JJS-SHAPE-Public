# Prime gaps as I Ching hexagrams, compared with the zeros. bit = 1 if gap > log p (the local average gap).
import json, numpy as np
from iching import hexa, NM
N = 200_000_000
sv = np.ones(N // 2, bool); sv[0] = False
for i in range(3, int(N**0.5) + 1, 2):
    if sv[i // 2]: sv[i*i // 2::i] = False
p = np.r_[2, 2 * np.nonzero(sv)[0] + 1].astype(np.int64)
p = p[p >= 11]; g = np.diff(p); b = (g > np.log(p[:-1])).astype(np.int8)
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
rng = np.random.default_rng(1)
print(f"primes 11..{N:.0e}: {len(b):,} gaps, share wide {b.mean():.3f}, neighbour-gap corr (normalised) {np.corrcoef(g[:-1]/np.log(p[:-2]), g[1:]/np.log(p[1:-1]))[0,1]:+.3f}")
print("  flips:", round(float(np.mean(b[1:] != b[:-1])), 4), " expected if independent:", round(2*b.mean()*(1-b.mean()), 4))
po, pmu, pz = zprofile(b, 20, rng)
z = np.array(json.load(open("zeros2000.json"))); u = z/(2*np.pi)*np.log(z/(2*np.pi*np.e)); s = np.diff(u); zb = (s > 1).astype(np.int8)
zo, zmu, zz = zprofile(zb, 1000, rng)
k = np.arange(1, 65)
r = np.corrcoef(pz[1:], zz[1:])[0, 1]
upP = [int(i) for i in k if pz[i] > 5 and per_offset_ok(b, pmu, 1)[i]]; dnP = [int(i) for i in k if pz[i] < -5 and per_offset_ok(b, pmu, -1)[i]]
upP.sort(key=lambda i: -pz[i]); dnP.sort(key=lambda i: pz[i])
print(f"correlation of the 64-hexagram preference profiles, primes vs zeros: {r:+.2f}")
print("primes favoured at all 6 starts (z>5):", [(NM[i-1], int(po[i]), round(float(pmu[i])), round(float(pz[i]), 0)) for i in upP])
print("primes avoided at all 6 starts (z<-5):", [(NM[i-1], int(po[i]), round(float(pmu[i])), round(float(pz[i]), 0)) for i in dnP])
zsv = json.load(open("survive.json"))["zeros"]; zu = {d["k"] for d in zsv["up"]}; zd = {d["k"] for d in zsv["dn"]}
print("overlap: favoured by both", [NM[i-1] for i in upP if i in zu], "| avoided by both", [NM[i-1] for i in dnP if i in zd])
print("opposite: favoured by primes but avoided by zeros", [NM[i-1] for i in upP if i in zd], "| reverse", [NM[i-1] for i in dnP if i in zu])
# complement symmetry: swap solid/broken -> does preference stay the same?
comp = {hexa([(x >> i) & 1 for i in range(6)]): hexa([1 - ((x >> i) & 1) for i in range(6)]) for x in range(64)}
for nm, zp in [("primes", pz), ("zeros", zz)]:
    print(f"  {nm}: correlation of each hexagram's preference with its opposite's: {np.corrcoef([zp[i] for i in k], [zp[comp[i]] for i in k])[0,1]:+.2f}")
json.dump(dict(r=float(r), pz=pz.tolist(), zz=zz.tolist(), po=po.tolist(), pmu=pmu.tolist(), up=upP, dn=dnP, n=int(len(b)), wide=float(b.mean())), open("primes_hex.json", "w"))
