"""3x3x2, map at site 1, split type, equal weights. For the supports NOT closed by the support-only arguments, test the
field-free no-cancellation bound: is Hc(Umax(j)) <= Hc(T) for some label j? (Umax(j) = {u} x (T_a U T_j) + {v} x (T_b U T_j).)
Orbits under S3 x S3 x S2 relabeling. Numerical Hc (L-BFGS restarts), so this is a map of what to certify, not a proof."""
import itertools, json, numpy as np, time
exec(open("lemmaE_push.py").read().split("st = {")[0])
cells = list(itertools.product(range(3), range(3), range(2))); idx = {c: k for k, c in enumerate(cells)}
left = json.load(open("lemmaE_332_hand_left.json"))
G = [(p, q, r) for p in itertools.permutations(range(3)) for q in itertools.permutations(range(3)) for r in itertools.permutations(range(2))]
def canon(b):
    S = [c for k, c in enumerate(cells) if (b >> k) & 1]
    return min(sum(1 << idx[(p[c[0]], q[c[1]], r[c[2]])] for c in S) for p, q, r in G)
t0 = time.time(); orbs = sorted({canon(b) for b in left}); print(len(orbs), "orbits", round(time.time() - t0), "s", flush=True)
def umax(S, j):
    T = set(S); a, b = [x for x in range(3) if x != j]; R = list(itertools.product(range(3), range(2)))
    return [(0,) + r for r in R if (a,) + r in T or (j,) + r in T] + [(1,) + r for r in R if (b,) + r in T or (j,) + r in T]
ok = 0; bad = []
for n, b in enumerate(orbs):
    S = [c for k, c in enumerate(cells) if (b >> k) & 1]; hT = Hc(S)[0]
    hs = [Hc(umax(S, j))[0] for j in range(3)]
    if min(hs) <= hT + 1e-6: ok += 1
    else: bad.append(dict(bits=b, hT=hT, hs=hs))
    if n % 500 == 0: print(n, ok, len(bad), round(time.time() - t0), "s", flush=True)
print("orbits closed by Umax:", ok, "of", len(orbs), "| not:", len(bad))
json.dump(dict(n_orbits=len(orbs), closed=ok, bad=bad), open("lemmaE_332_umax.json", "w"))
