"""The tower, smoothed (2026-12-15, Jason Viera Sr.: next step after "Can we build it in?").
Goldston-Yildirim truncation: Lambda_R(n) = sum_{d | n, d <= R} mu(d) log(R/d) (the tower with weight log(R/q) instead of
a sharp cut). For R >= n it equals Lambda(n) exactly. Height R = X^theta. Measured on n <= X:
  A = sum Lambda_R Lambda / (X log R)  (should be 1: it is a theorem for theta <= 1/2, via Bombieri-Vinogradov;
      beyond 1/2 it needs the Elliott-Halberstam conjecture),
  corr(Lambda_R, Lambda) (heuristic sqrt(theta)), and the share of primes in (X/2, X] that the smoothed tower ranks in its
  top pi-count. Question: does anything special happen at theta = 1/2?  Usage: python3 smooth_tower.py"""
import json, numpy as np
def mu_sieve(N):
    mu = np.ones(N+1, np.int64); isp = np.ones(N+1, bool); isp[:2] = False
    for p in range(2, N+1):
        if isp[p]:
            isp[2*p::p] = False; mu[p::p] *= -1; mu[p*p::p*p] = 0
    mu[0] = 0; return mu
out = []
for X in (10**5, 10**6):
    mu = mu_sieve(X); Lam = np.zeros(X+1)
    isp = np.ones(X+1, bool); isp[:2] = False
    for p in range(2, int(X**.5)+1):
        if isp[p]: isp[p*p::p] = False
    for p in np.nonzero(isp)[0]:
        q = p
        while q <= X: Lam[q] = np.log(p); q *= p
    for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        R = X**th; LR = np.zeros(X+1)
        for d in range(1, int(R)+1):
            if mu[d]: LR[d::d] += mu[d]*np.log(R/d)
        n = slice(2, X+1)
        A = float(np.sum(LR[n]*Lam[n])/(X*np.log(R)))
        B = float(np.sum(LR[n]**2)/(X*np.log(R)))
        corr = float(np.corrcoef(LR[n], Lam[n])[0, 1])
        top = np.arange(X//2+1, X+1); k = int(isp[top].sum()); rank = top[np.argsort(-LR[top])[:k]]
        share = float(isp[rank].mean())
        out.append(dict(X=X, theta=th, A=A, B=B, corr=corr, top_share=share))
        print(f"X = {X:.0e}, height R = X^{th:.1f}: sum(L_R L)/(X log R) = {A:.3f}, sum(L_R^2)/(X log R) = {B:.3f}, "
              f"corr = {corr:.3f} (sqrt theta = {th**.5:.3f}), primes among its top picks = {share:.3f}", flush=True)
json.dump(out, open('smooth_tower.json', 'w'), indent=1)
