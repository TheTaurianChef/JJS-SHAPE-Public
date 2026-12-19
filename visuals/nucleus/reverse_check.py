import numpy as np, json
from iching import hexa, NM
N = 200_000_000
sv = np.ones(N // 2, bool); sv[0] = False
for i in range(3, int(N**0.5) + 1, 2):
    if sv[i // 2]: sv[i*i // 2::i] = False
p = np.r_[2, 2 * np.nonzero(sv)[0] + 1].astype(np.int64); del sv
p = p[p >= 11]; g = np.diff(p)
code6 = lambda bb: sum(bb[i:len(bb) - 5 + i].astype(np.int64) << i for i in range(6))
TAB = np.array([hexa([(x >> i) & 1 for i in range(6)]) for x in range(64)])
def pair_diffs(b, blocks=20):
    out = []
    for blk in np.array_split(b, blocks):
        c = np.bincount(TAB[code6(blk)], minlength=65); out.append(c)
    return np.array(out)
rev = {k: hexa([(x >> i) & 1 for i in range(6)][::-1]) for x in range(64) for k in [hexa([(x >> i) & 1 for i in range(6)])]}
pairs = [(10, 9), (34, 33), (51, 52), (19, 20)]   # Treading/Small Taming, Great Power/Retreat, Thunder/Keeping Still, Approach/Contemplation
for nm, thr in [("threshold log p of the gap's first prime", np.log(p[:-1])), ("threshold log of the gap's midpoint", np.log((p[:-1] + p[1:]) / 2)),
                ("threshold: fixed mean in 1M-gap windows", None)]:
    if thr is None:
        thr = np.repeat([w.mean() for w in np.array_split(g, len(g) // 1_000_000)], [len(w) for w in np.array_split(g, len(g) // 1_000_000)])
    b = (g > thr).astype(np.int8); C = pair_diffs(b)
    print(nm)
    for a, r in pairs:
        d = C[:, a] - C[:, r]; print(f"   {NM[a-1]:14s} minus {NM[r-1]:16s}: total {C[:, a].sum() - C[:, r].sum():+7d}  blocks with same sign {np.sum(np.sign(d) == np.sign(d.sum()))}/20")
# gap-level check, no threshold at all: are gap pairs (a,b) as common as (b,a)? and triples?
from collections import Counter
t = Counter(zip(g[:-2].tolist(), g[1:-1].tolist(), g[2:].tolist()))
asym = sorted(((t[(x, y, z)] - t[(z, y, x)]) / np.sqrt(t[(x, y, z)] + t[(z, y, x)] + 1), (x, y, z), t[(x, y, z)], t[(z, y, x)]) for (x, y, z) in t if x < z and t[(x, y, z)] + t[(z, y, x)] > 2000)
print("raw gap triples (a,b,c) vs reversed (c,b,a), most lopsided:", asym[:3], asym[-3:])
