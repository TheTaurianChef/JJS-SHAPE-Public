"""Certified comparison for Lemma E at 3x3x2 (split at site 1, equal weights), 2026-12-18.
For each of the 3,177 leftover orbits T: LB = value_T(P) for the optimiser's P (a lower bound for ANY P: Hc is a max);
UB_j = certified min-max bound M(Umax(j); Q) from cert_ub_232.json (explicit Q). Closed if min_j UB_j <= LB (margin reported).
Rounding: values recomputed in float64; margins below 1e-9 are flagged as 'tie' for exact treatment."""
import itertools, json, numpy as np, time
exec(open("lemmaE_push.py").read().split("st = {")[0]); exec(open("cert_ub.py").read())
tab = json.load(open("cert_ub_232.json"))
d2 = (2, 3, 2); c2 = list(itertools.product(*[range(d) for d in d2])); i2 = {c: k for k, c in enumerate(c2)}
G2 = [(p, q, r) for p in itertools.permutations(range(2)) for q in itertools.permutations(range(3)) for r in itertools.permutations(range(2))]
def canon2(S):
    return min(sum(1 << i2[(p[c[0]], q[c[1]], r[c[2]])] for c in S) for p, q, r in G2)
cells = list(itertools.product(range(3), range(3), range(2)))
orbs = json.load(open("lemmaE_332_umax.json"))  # only counts; rebuild orbit list
exec(open("lemmaE_332_umax.py").read().split("def umax")[0].split("left = json.load")[0])
left = json.load(open("lemmaE_332_hand_left.json"))
G = [(p, q, r) for p in itertools.permutations(range(3)) for q in itertools.permutations(range(3)) for r in itertools.permutations(range(2))]
idx = {c: k for k, c in enumerate(cells)}
canon = lambda b: min(sum(1 << idx[(p[c[0]], q[c[1]], r[c[2]])] for c in cells if (b >> idx[c]) & 1) for p, q, r in G)
orbs = sorted({canon(b) for b in left}); print(len(orbs), "orbits", flush=True)
def umax(S, j):
    T = set(S); a, b = [x for x in range(3) if x != j]; R = list(itertools.product(range(3), range(2)))
    return [(0,) + r for r in R if (a,) + r in T or (j,) + r in T] + [(1,) + r for r in R if (b,) + r in T or (j,) + r in T]
w = [0.5, 0.5, 0.5]; out = []; t0 = time.time()
for n, b in enumerate(orbs):
    S = [c for c in cells if (b >> idx[c]) & 1]; hT, P = Hc(S); LB = value(S, P)
    best = None
    for j in range(3):
        e = tab[str(canon2(umax(S, j)))]; 
        if best is None or e["UB"] < best[1]: best = (j, e["UB"], e["Hc"])
    out.append(dict(bits=b, LB=LB, j=best[0], UB=best[1], HcU=best[2], margin=LB - best[1]))
    if n % 500 == 0: print(n, round(time.time() - t0), "s", flush=True)
m = np.array([o["margin"] for o in out])
print("closed with margin > 1e-9:", int((m > 1e-9).sum()), "| ties |m|<=1e-9:", int((abs(m) <= 1e-9).sum()), "| open (UB > LB):", int((m < -1e-9).sum()))
json.dump(out, open("cert_332.json", "w"))
