"""Tightness of the certified bound on every 2x3x2 support (orbits under S2 x S3 x S2), equal weights."""
import itertools, json, numpy as np
exec(open("lemmaE_push.py").read().split("st = {")[0]); exec(open("cert_ub.py").read())
dims = (2, 3, 2); cells = list(itertools.product(*[range(d) for d in dims])); idx = {c: k for k, c in enumerate(cells)}
G = [(p, q, r) for p in itertools.permutations(range(2)) for q in itertools.permutations(range(3)) for r in itertools.permutations(range(2))]
canon = lambda b: min(sum(1 << idx[(p[c[0]], q[c[1]], r[c[2]])] for c in cells if (b >> idx[c]) & 1) for p, q, r in G)
orbs = sorted({canon(b) for b in range(1, 1 << 12)}); print(len(orbs), "orbits", flush=True)
w = [0.5, 0.5, 0.5]; table = {}; gaps = []
for b in orbs:
    S = [c for c in cells if (b >> idx[c]) & 1]
    h = Hc(S)[0]; u, Qs = ub(S, dims, w)
    table[b] = dict(Hc=h, UB=u, Q=[q.tolist() for q in Qs]); gaps.append(u - h)
gaps = np.array(gaps)
print("UB - Hc: tight (<1e-6):", int((gaps < 1e-6).sum()), "| max gap", round(gaps.max(), 4), "| any UB < Hc (bug):", int((gaps < -1e-6).sum()))
json.dump({str(k): v for k, v in table.items()}, open("cert_ub_232.json", "w"))
