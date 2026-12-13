"""Seismic map of the seam between the two halves of the dense facet, and what the primes do at the same heights.
 seam slack s(T) = 1 - coupling (Schur, two halves); quakes = heights in the thinnest 10% of slack
 zeros: smallest gap and largest gap among the 8 zeros nearest T (in mean gaps), count of zeros within 1.5 of T
 primes: size of the prime push across the seam ||C_L^* P_LR C_R||, its share of the seam's pressure, and the plain prime
         sum D(t) = sum Lambda(n) n^{-1/2-it} cos^2(pi log n / 2 log N) at N = T and N = T^2 (|D|^2 / mean)
Spearman correlations with the slack, quake vs calm averages, and the slack left after setting the quakes aside.
Usage: python3 seismic.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
from scipy.stats import spearmanr
import fixeddir as F
n = F.n; h = n//2; L = np.arange(h); R = np.arange(h, n)
def wh(K): e, U = la.eigh(K); return U @ np.diag(e**-.5) @ U.conj().T
CL, CR = wh(F.K0[np.ix_(L, L)]), wh(F.K0[np.ix_(R, R)])
slack, push, pshare = [], [], []
for M, P in zip(F.M0, F.Ps):
    ML, MR, MLR = M[np.ix_(L, L)], M[np.ix_(R, R)], M[np.ix_(L, R)]
    slack.append(1 - la.norm(wh(ML) @ MLR @ wh(MR), 2))
    push.append(la.norm(CL.conj().T @ P[np.ix_(L, R)] @ CR, 2))
    Pi = M - P; pshare.append(la.norm(wh(Pi[np.ix_(L, L)]) @ P[np.ix_(L, R)] @ wh(Pi[np.ix_(R, R)]), 2))
slack, push, pshare = map(np.array, (slack, push, pshare))
gap = 2*math.pi/math.log(np.mean(F.Ts)/(2*math.pi)); ming, maxg, cnt = [], [], []
for T in F.Ts:
    g = np.sort(F.gam_all[np.argsort(np.abs(F.gam_all - T))[:8]]); d = np.diff(g)/gap
    ming.append(d.min()); maxg.append(d.max()); cnt.append(np.sum(np.abs(F.gam_all - T) < 1.5))
def Dsum(N):
    s2 = np.ones(N + 1, bool); s2[:2] = False
    for p in range(2, int(N**.5) + 1):
        if s2[p]: s2[p*p::p] = False
    nn, lam = [], []
    for p in np.nonzero(s2)[0]:
        x = int(p)
        while x <= N: nn.append(x); lam.append(math.log(p)); x *= int(p)
    nn = np.array(nn, float); a = np.array(lam)/np.sqrt(nn)*np.cos(np.pi*np.log(nn)/(2*math.log(N)))**2; ln = np.log(nn)
    D = np.concatenate([np.exp(-1j*np.outer(F.Ts[i:i+50], ln)) @ a for i in range(0, len(F.Ts), 50)]); m = np.abs(D)**2
    return m/m.mean()
T0 = int(F.Tlo); DT, DT2 = Dsum(T0), Dsum(T0**2)
quake = slack <= np.percentile(slack, 10)
print(f"T in [{F.Tlo:g},{F.Thi:g}], {len(F.Ts)} heights, {n} bumps cut {h}+{n-h}")
print(f"  seam slack: median {np.median(slack)*100:.3f}%, 10th pct {np.percentile(slack,10)*100:.3f}%, min {slack.min()*100:.4f}%")
rows = [("smallest zero gap (mean gaps)", ming), ("largest zero gap", maxg), ("zeros within 1.5 of T", cnt),
        ("prime push across the seam", push), ("prime push / seam pressure", pshare), ("prime sum |D|^2, length T", DT), ("prime sum |D|^2, length T^2", DT2)]
print(f"  {'quantity':32s} {'corr. with slack':>17} {'in quakes':>10} {'calm':>8}")
for name, v in rows:
    v = np.asarray(v, float); r = spearmanr(slack, v).correlation
    print(f"  {name:32s} {r:17.2f} {v[quake].mean():10.3f} {v[~quake].mean():8.3f}")
for drop in (0, 10, 25, 50):
    keep = slack >= np.percentile(slack, drop) if drop else np.ones(len(slack), bool)
    print(f"  set aside the thinnest {drop:2d}%: smallest slack left {slack[keep].min()*100:.3f}%   (prime push / pressure, worst left {pshare[keep].max():.4f})")
