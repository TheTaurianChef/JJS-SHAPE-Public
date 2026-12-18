"""Property 3 test (2026-12-18): does the best-basis price Hm behave the same over F_p for every p?
For 2x2x2 tensors the GL(2)^3 type over a field is set by flattening ranks and the Cayley hyperdeterminant Det:
Det != 0 square -> GHZ (two cells, price 1.5); Det != 0 NON-square (p odd) -> 'non-split GHZ' (no basis over F_p makes it two cells);
Det = 0 with full flattenings -> W. Over Q, Det's square class is fixed, but mod p a non-square integer is a square for half the
primes. So if non-split GHZ is priced differently from GHZ, H_p differs from H_Q at INFINITELY many primes, and a product formula
0 <= sum_p (H - B_p) <= log||U|| cannot hold for the plain support price. Computes Hm (equal weights) by type over F_3 (all of
GL(2,3)^3) and F_5 (random bases, an upper bound)."""
import itertools, numpy as np, sys, json
sys.argv = ["x", "0.5,0.5,0.5", "0", "0"]
exec(open("product.py").read().split("cells = list")[0])
cells = list(itertools.product(range(2), repeat=3))
price = {}
for m in range(1, 256):
    S = [c for k, c in enumerate(cells) if (m >> k) & 1]; price[m] = Hc(S, restarts=10, seed=m)[0]
price[0] = 0.0
bitw = np.array([1 << k for k in range(8)])
def det(a):
    a000,a001,a010,a011,a100,a101,a110,a111 = [int(a[c]) for c in cells]
    return (a000**2*a111**2 + a001**2*a110**2 + a010**2*a101**2 + a100**2*a011**2
            - 2*(a000*a001*a110*a111 + a000*a010*a101*a111 + a000*a100*a011*a111 + a001*a010*a101*a110 + a001*a100*a011*a110 + a010*a100*a011*a101)
            + 4*(a000*a011*a101*a110 + a001*a010*a100*a111))
def gl2(p): return [np.array(m).reshape(2, 2) for m in itertools.product(range(p), repeat=4) if (m[0]*m[3] - m[1]*m[2]) % p]
def Hm(T, p, G, sample=None, rng=None):
    best = 9.0
    if sample is None:
        # vectorized over all g0 for fixed g1, g2
        G0 = np.stack(G)
        for g1 in G:
            for g2 in G:
                U = np.einsum('nai,bj,ck,ijk->nabc', G0, g1, g2, T) % p
                masks = ((U.reshape(len(G), 8) != 0) * bitw).sum(1)
                best = min(best, min(price[int(x)] for x in set(masks.tolist())))
    else:
        for _ in range(sample):
            g = [G[i] for i in rng.integers(0, len(G), 3)]
            U = np.einsum('ai,bj,ck,ijk->abc', *g, T) % p; best = min(best, price[int(((U.reshape(8) != 0) * bitw).sum())])
    return best
def kind(T, p):
    r = [np.linalg.matrix_rank(np.moveaxis(T, v, 0).reshape(2, 4) % p) for v in range(3)]   # rank mod p via brute force below
    def rk(M):
        M = M % p
        if not M.any(): return 0
        for a in range(p):
            for b in range(p):
                if (a or b) and not ((a * M[0] + b * M[1]) % p).any(): return 1
        return 2
    r = [rk(np.moveaxis(T, v, 0).reshape(2, 4)) for v in range(3)]
    if 2 not in r: return "rank<=1" if any(r) else "zero"
    if r.count(2) < 3: return "EPR-type"
    d = det(T) % p
    if d == 0: return "W"
    sq = {(x * x) % p for x in range(1, p)}
    return "GHZ" if d in sq else "non-split GHZ"
rng = np.random.default_rng(1); out = {}
for p, n_t, sample in ((3, 40, None), (5, 24, 60000)):
    G = gl2(p); byk = {}
    for _ in range(n_t * 6):
        T = rng.integers(0, p, (2, 2, 2)); k = kind(T, p)
        if k in ("zero", "rank<=1") or len(byk.get(k, [])) >= (n_t if k in ("GHZ", "non-split GHZ", "W") else 6): continue
        byk.setdefault(k, []).append(Hm(T, p, G, sample, rng))
    out[p] = {k: (round(min(v), 4), round(max(v), 4), len(v)) for k, v in byk.items()}
    print(f"F_{p}: " + "; ".join(f"{k}: Hm {lo}..{hi} ({n} tensors)" for k, (lo, hi, n) in out[p].items()), flush=True)
json.dump({str(k): v for k, v in out.items()}, open("prop3_fields.json", "w"))
