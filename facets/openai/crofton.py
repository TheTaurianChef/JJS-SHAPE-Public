"""Candidate shortcut for OpenAI's geometric tensor price H (Euclidean-geometry paper, Thm 1.1) on 0/1 'label' tensors:
  Hc(T; x) = max over distributions P on the support of  (1/2) * int_0^pi  sum_{cuts along direction theta} gap * I(L ; R) d theta
where for each direction the sites are sorted by projection, each gap between consecutive projections is a cut, and
I(L;R) is the mutual information (bits) between the labels held left and right of the cut. (Cauchy-Crofton: (1/2) int width
= half perimeter = mean width W in the plane.) Their intro notes that averaging log RANKS over cuts fails additivity on
direct sums; mutual information with a max over P is the entropy version. Here: check it against every value they state."""
import math, itertools, numpy as np
from collections import Counter
def H(c):
    n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values() if v)
def MI(supp, w, L):  # supp: list of tuples (one entry per index), w: probabilities, L: set of index positions on left
    jL, jR, jA = Counter(), Counter(), Counter()
    for t, p in zip(supp, w):
        a = tuple(t[k] for k in range(len(t)) if k in L); b = tuple(t[k] for k in range(len(t)) if k not in L)
        jL[a] += p; jR[b] += p; jA[(a, b)] += p
    h = lambda c: -sum(v * math.log2(v) for v in c.values() if v > 0)
    return h(jL) + h(jR) - h(jA)
def price(supp, w, pos, n=720):  # pos: site (x,y) of each index
    tot = 0.0
    for th in np.linspace(0, math.pi, n, endpoint=False):
        d = np.array([math.cos(th), math.sin(th)]); pr = [float(np.dot(d, p)) for p in pos]
        order = sorted(range(len(pos)), key=lambda k: pr[k])
        for a in range(len(order) - 1):
            gap = pr[order[a + 1]] - pr[order[a]]
            if gap > 1e-12: tot += gap * MI(supp, w, set(order[:a + 1]))
    return 0.5 * tot * (math.pi / n)
uni = lambda s: [1 / len(s)] * len(s)
tri = [(0, 0), (1, 0), (0.5, math.sqrt(3) / 2)]
q = 2; s = 2
cases = []
supp = [(a, a) for a in range(q)]; cases.append(("binary wire, length 1", price(supp, uni(supp), [(0, 0), (1, 0)]), 1.0))
supp = [(a, a, a) for a in range(q)]; cases.append(("one bit shared on unit triangle (half perimeter)", price(supp, uni(supp), tri), 1.5))
supp = [((i, j), (j, k), (k, i)) for i in range(q) for j in range(q) for k in range(q)]
cases.append(("three independent wires on triangle (perimeter)", price(supp, uni(supp), tri), 3.0))
supp = [((i, j), (j, k), (i, j, k)) for i in range(s) for j in range(s) for k in range(s)]
cases.append(("all products X_ij Y_jk (j at 3 sites, i,k at 2): 3.5 log s", price(supp, uni(supp), tri), 3.5))
supp = [((i, j), (j, k), (i, k)) for i in range(s) for j in range(s) for k in range(s)]
cases.append(("matrix multiplication <s,s,s>: 3 log s", price(supp, uni(supp), tri), 3.0))
supp = [(a, a, a) for a in range(q)]; cases.append(("copy on the segment midpoint: no extra cost", price(supp, uni(supp), [(0, 0), (1, 0), (0.5, 0)]), 1.0))
for name, got, want in cases: print(f"  {name:58s} formula {got:.3f}   paper {want:.3f}   {'OK' if abs(got-want) < 0.02 else 'DIFF'}")
# direct sum on the unit square: U = horizontal wire, V = vertical wire (their counterexample for averaged log ranks)
sq = [(0, 0), (1, 0), (0, 1), (1, 1)]
U = [(('U', a), ('U', a), ('U', 0), ('U', 0)) for a in range(2)]        # wire between sites 0 and 1
V = [(('V', 0), ('V', a), ('V', 0), ('V', a)) for a in range(2)]        # wire between sites 1 and 3
best = max((price(U + V, [l / 2] * 2 + [(1 - l) / 2] * 2, sq, 360), l) for l in np.linspace(0.05, 0.95, 19))
pU = price(U, uni(U), sq, 360); W = 2.0
print(f"  direct sum U+V on unit square: formula {best[0]:.3f} (lambda {best[1]:.2f});  additivity requires "
      f"W log2(2^(pU/W) + 2^(pV/W)) = {W*math.log2(2*2**(pU/W)):.3f}  {'OK' if abs(best[0]-W*math.log2(2*2**(pU/W)))<0.03 else 'DIFF'}")
