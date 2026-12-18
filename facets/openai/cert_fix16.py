"""The 16 orbits the min-max certificate misses (2026-12-18). Exact argument:
(a) Constant-context collapse: in each Umax, the labels X2 in {1, 2} occur only in cells with the SAME (X1, X3). Writing X2 = (Y, Z)
    with Y = [X2 != 0], each cut's mutual information equals that of the merged tensor (X1, Y, X3) (the chain-rule extra term is
    conditioned on Y = 1, where the other two coordinates are constant). So Hc(U) = Hc(merged U) <= w1 + w2 + w3 (2x2x2 capacity).
(b) T contains an antipodal pair (all three coordinates differ): Hc(T) >= w1 + w2 + w3. So Hc(U) <= Hc(T), any weights."""
import itertools, json
d = json.load(open("cert_332.json")); cells = list(itertools.product(range(3), range(3), range(2)))
def umax(S, j):
    T = set(S); a, b = [x for x in range(3) if x != j]; R = list(itertools.product(range(3), range(2)))
    return [(0,) + r for r in R if (a,) + r in T or (j,) + r in T] + [(1,) + r for r in R if (b,) + r in T or (j,) + r in T]
ok_a = ok_b = n = 0
for o in [x for x in d if x["margin"] < -1e-9]:
    S = [c for k, c in enumerate(cells) if (o["bits"] >> k) & 1]; U = umax(S, o["j"]); n += 1
    ctx = {(c[0], c[2]) for c in U if c[1] != 0}; ok_a += len(ctx) == 1
    ok_b += any(all(x != y for x, y in zip(a, b)) for a, b in itertools.combinations(S, 2))
print(f"{n} orbits: constant context in U: {ok_a}; antipodal pair in T: {ok_b}")
