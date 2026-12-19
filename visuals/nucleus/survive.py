# Which hexagrams are favoured (or avoided) at EVERY one of the six starting points? 2000 zeros vs 2000 random gaps.
import json, numpy as np, collections
from iching import hexa, NM
z = np.array(json.load(open("zeros2000.json")))
u = z/(2*np.pi)*np.log(z/(2*np.pi*np.e)) + 7/8; s = np.diff(u); s /= s.mean()
rng = np.random.default_rng(9)
sets = {"zeros": (s > 1).astype(int), "random": (rng.exponential(1, len(s)) > 1).astype(int)}
R = 1000; out = {}
for name, b in sets.items():
    n = len(b); obs = np.zeros((6, 65)); sh = np.zeros((R, 6, 65))
    def count(bb, M):
        for o in range(6):
            for i in range(o, n - 5, 6): M[o, hexa(list(bb[i:i+6]))] += 1
    count(b, obs)
    for r in range(R): count(rng.permutation(b), sh[r])
    mu = sh.mean(0); sd = sh.std(0) + 1e-9
    zsc = (obs - mu) / sd                     # per offset
    tot = obs.sum(0); tmu = sh.sum(1).mean(0); tsd = sh.sum(1).std(0) + 1e-9; tz = (tot - tmu) / tsd
    up = [k for k in range(1, 65) if (obs[:, k] > mu[:, k]).all() and tz[k] > 3]
    dn = [k for k in range(1, 65) if (obs[:, k] < mu[:, k]).all() and tz[k] < -3]
    up.sort(key=lambda k: -tz[k]); dn.sort(key=lambda k: tz[k])
    out[name] = dict(up=[dict(k=k, name=NM[k-1], obs=obs[:, k].astype(int).tolist(), exp=np.round(mu[:, k], 1).tolist(), z=round(float(tz[k]), 1)) for k in up],
                     dn=[dict(k=k, name=NM[k-1], obs=obs[:, k].astype(int).tolist(), exp=np.round(mu[:, k], 1).tolist(), z=round(float(tz[k]), 1)) for k in dn],
                     ones=float(b.mean()))
    print(f"== {name}: {n} bits, share of 1s {b.mean():.2f}. Favoured at all 6 starting points (overall z > 3): {len(up)}; avoided at all 6 (z < -3): {len(dn)}")
    for d in out[name]["up"]: print("  +", d["name"], "per start", d["obs"], "chance", d["exp"], "z", d["z"])
    for d in out[name]["dn"]: print("  -", d["name"], "per start", d["obs"], "chance", d["exp"], "z", d["z"])
json.dump(out, open("survive.json", "w"), ensure_ascii=False)
