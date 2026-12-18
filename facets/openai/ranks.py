"""Small working models of OpenAI's ERH sketch (sections 1.2, 2.1, 2.4), built to see each step happen.
 A. One determinant for all primes (sec 2.1): n = Vandermonde det of y = 0..M; p^floor(j/p) per column ->
    sum_p sum_j floor(j/p) log p <= log|n| <= d log H; normalized: sum_p c_p log p <= log H, c_p -> 1/p (Mertens).
 B. Rank as distinct labels (sec 2.4): rows (u, v, b), u < q^m, v, b < q; y = u + q^m v.
    ranks of labels u, (u,c), (u,c,y) for c = v and for c = (v - b) mod q.  Paper: q^m, q^(m+1), q^(m+1|m+2).
 C. Planting the power (eq. digit-power): c = (v - b^m) mod q with m a power of q; z = (q b)^m.
 D. Grouped vs separate (sec 2.4 'why the plane'): tensor T = sum_i e_i (x) e_w(i) (x) e_z(i) (x) [e_y(i)].
    Grouped (w,z) as one index: adding y never raises the flattening rank. Separate: flattening i|(w) vs i|(w,y) etc."""
import math, itertools, numpy as np
from fractions import Fraction
def primes(N):
    return [p for p in range(2, N + 1) if all(p % d for d in range(2, int(p ** .5) + 1))]
print("A. one determinant for all primes (y = 0..M, H = M)")
for M in (4, 10, 50, 200, 1000):
    d = M * (M + 1) // 2
    logn = sum(math.lgamma(k + 1) for k in range(1, M + 1))            # n = prod k! for y = 0..M
    lhs = sum(sum(j // p for j in range(1, M + 1)) * math.log(p) for p in primes(M))
    mert = sum(math.log(p) / p for p in primes(M))
    ok = "" if M > 10 else f"  n = {math.prod(math.factorial(k) for k in range(1, M + 1))}"
    print(f"  M={M:5d}: sum floor(j/p) log p = {lhs:12.1f} <= log|n| = {logn:12.1f} <= d log H = {d*math.log(M):12.1f};"
          f" normalized {lhs/d:.3f} <= log M = {math.log(M):.3f}; Mertens sum (log p)/p = {mert:.3f}{ok}")
def rank_of_labels(rows, key):
    return len({key(r) for r in rows})
print("\nB/C. rank = number of distinct labels; rows (u, v, b)")
for q, m in ((2, 1), (2, 2), (3, 1), (3, 3), (5, 1)):
    rows = [(u, v, b) for u in range(q ** m) for v in range(q) for b in range(q)]
    y = lambda r: r[0] + q ** m * r[1]
    for name, c in (("c = v", lambda r: r[1]), ("c = (v - b) mod q", lambda r: (r[1] - r[2]) % q),
                    ("c = (v - b^m) mod q", lambda r: (r[1] - pow(r[2], m)) % q)):
        R = [rank_of_labels(rows, lambda r: r[0]), rank_of_labels(rows, lambda r: (r[0], c(r))),
             rank_of_labels(rows, lambda r: (r[0], c(r), y(r)))]
        print(f"  q={q} m={m} {name:20s}: ranks u, (u,c), (u,c,y) = {R}  -> y gains x{R[2]//R[1]}")
    fro = all(pow(b, m, q) == b % q for b in range(q))
    print(f"      Frobenius b^m = b mod q for all b: {fro}")
print("\nD. grouped vs separate indices for y = w + z (w = q^m (v - b^m), z = (q b)^m), rows i = (u, v, b)")
def flat_rank(entries, row_idx, col_idx):
    R = {}; C = {}
    for e in entries:
        R.setdefault(tuple(e[k] for k in row_idx), len(R)); C.setdefault(tuple(e[k] for k in col_idx), len(C))
    A = np.zeros((len(R), len(C)))
    for e in entries: A[R[tuple(e[k] for k in row_idx)], C[tuple(e[k] for k in col_idx)]] += 1
    return np.linalg.matrix_rank(A)
for q, m in ((2, 1), (3, 1), (2, 2)):
    ent = []
    for u in range(q ** m):
        for v in range(q):
            for b in range(q):
                w = q ** m * (v - pow(b, m)) + u; z = (q * b) ** m; ent.append(((u, v, b), w, z, w + z))
    # index positions: 0 = i, 1 = w, 2 = z, 3 = y
    g1 = flat_rank(ent, [0], [1, 2]); g2 = flat_rank(ent, [0], [1, 2, 3])
    s1 = flat_rank(ent, [1], [0, 2]); s2 = flat_rank(ent, [1], [0, 2, 3])
    s3 = flat_rank(ent, [1, 2], [0]); s4 = flat_rank(ent, [2], [0, 1])
    print(f"  q={q} m={m}: grouped (w,z): rank i|(w,z) {g1} -> i|(w,z,y) {g2} (no gain);"
          f"  separate: w|(i,z) {s1} -> w|(i,z,y) {s2};  z|(i,w) {s4};  distinct y {len({e[3] for e in ent})}")
