"""Hermitian curve checks (31 Dec): (1) x^(p+1)+y^(p+1)+z^(p+1)=0 over F_{p^2k}: Frobenius acts as the scalar -p on all 2g directions,
so N_k = q^k + 1 - 2g(-p)^k  (maximal at odd k, MINIMAL at even k). (2) A quotient (y^((p+1)/d) = x^p + x) inherits maximality (Kleiman/Serre)."""
import itertools, json
def gf(p, n):
    # find irreducible monic poly of degree n with a primitive root x; build exp/log tables
    for coeffs in itertools.product(range(p), repeat=n):
        def mulx(v):  # v: tuple of n coeffs low->high; multiply by x mod f
            top = v[-1]; w = (0,) + v[:-1]
            return tuple((w[i] - top * coeffs[i]) % p for i in range(n))
        v = (1,) + (0,) * (n - 1); seen = {}; exp = []
        for k in range(p ** n - 1):
            if v in seen: break
            seen[v] = k; exp.append(v); v = mulx(v)
        if len(exp) == p ** n - 1 and v == (1,) + (0,) * (n - 1):
            return exp, seen
    raise ValueError
def count_proj(p, n, fpow):
    q = p ** n; exp, log = gf(p, n); Q = q - 1
    zero = (0,) * n
    elems = [zero] + exp
    def pw(e, k):  # element^k as log index or None for zero
        return None if e == zero else (log[e] * k) % Q
    def add(a, b): return tuple((x + y) % p for x, y in zip(a, b))
    # value of t^fpow for each element
    val = [zero if pw(e, fpow) is None else exp[pw(e, fpow)] for e in elems]
    from collections import Counter
    c = Counter(val)
    # projective points of X^f + Y^f + Z^f = 0: count affine solutions (x,y,z) != 0, divide by q-1
    tot = 0
    for v1, c1 in c.items():
        for v2, c2 in c.items():
            s = add(v1, v2); neg = tuple((-x) % p for x in s)
            tot += c1 * c2 * c.get(neg, 0)
    return (tot - 1) // (q - 1)
out = {}
for p, ks in [(2, [1, 2, 3]), (3, [1, 2]), (5, [1])]:
    g = p * (p - 1) // 2
    for k in ks:
        q = p ** (2 * k); N = count_proj(p, 2 * k, p + 1)
        out[f"p={p} over F_{p}^{2*k}"] = dict(points=N, formula=q + 1 - 2 * g * (-p) ** k, hasse_weil_max=q + 1 + 2 * g * p ** k,
                                              hasse_weil_min=q + 1 - 2 * g * p ** k)
print(json.dumps(out, indent=1)); json.dump(out, open("experiments/hermitian_link.json", "w"), indent=1)
