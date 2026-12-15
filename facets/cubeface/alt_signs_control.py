"""Control for alt_signs.py: same lattice search on random integers of the same sizes as the cleared Bernoulli values.
If the random numbers do as well, the signed cancellation is pigeonhole, not Kummer.  Usage: python3 alt_signs_control.py"""
import math, random
from fpylll import IntegerMatrix, LLL
exec(open('alt_signs.py').read().split('# baseline')[0])
random.seed(1)
P5 = 5*7*11*13
def run(Avals, e, W=1):
    M = 5**e*7**e*11**(e//2)*13**(e//2); n = len(Avals); BIG = 10**900
    B = IntegerMatrix(n+1, n+2)
    for j in range(n):
        B[j, j] = W; B[j, n] = Avals[j]; B[j, n+1] = BIG*(Avals[j] % M)
    B[n, n+1] = BIG*M
    LLL.reduction(B); best = None
    for r in range(n+1):
        if B[r, n+1] != 0: continue
        c = [B[r, j] for j in range(n)]
        N = sum(ci*x for ci, x in zip(c, Avals))
        if N == 0: continue
        g = 0
        for p in P:
            v = 0
            while N % p == 0: N //= p; v += 1
            g += v*math.log(p)
        N0 = abs(sum(ci*x for ci, x in zip(c, Avals))); H = max(abs(ci) for ci in c)
        rat = g/(math.log(N0) + math.log(H))
        if best is None or rat > best[0]: best = (rat, g, math.log(N0), math.log(H))
    return best
print("e  | Bernoulli: honest ratio | random same size: honest ratio")
for e in (2, 4, 6, 8, 10):
    rb = run(A, e)
    rr = [run([random.randrange(abs(x)//2, abs(x)) * (1 if x > 0 else -1) for x in A], e) for _ in range(5)]
    print(f"{e:2d} | {rb[0]:.3f}                   | {sum(r[0] for r in rr)/5:.3f} (mean of 5)")
