import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
"""Weil's test for the Hecke L-functions L(s, xi_k) of the Gaussian integers, from the primes.
xi_k((alpha)) = (alpha/|alpha|)^(4k);  k = 0 gives zeta_Q(i) = zeta * L(s, chi_-4).
Completed: pi^(-s) Gamma(s + 2|k|) L(s, xi_k).  For a facet of tuned bumps (positions x on the log-norm axis):
 Q = [k=0: pole] + arch_k(x) - 2 log(pi) K(x) - sum_n c_k(n)/sqrt(n) (K(log n - x) + K(log n + x)),
 arch_k(x) = (1/2pi) int hhat(r)^2 cos(x r) 2 Re psi(1/2 + 2|k| + i r) dr,
 c_k(p^j) = 2 log p cos(4 k j theta_p) (split p = a^2 + b^2, theta = atan2(b, a)),
 c_k(p^(2j)) = 2 log p (inert p = 3 mod 4),  c_k(2^j) = log 2 cos(pi k j) (ramified)."""
import sys, math, numpy as np
from scipy.special import psi
sys.path.insert(0,_os.path.join(_HERE,'..')); import pside as P

def gaussian_powers(M, kmax):
    """arrays (log n, weight_k for k = 0..kmax) over n <= M with c_k(n)/sqrt(n)."""
    M = int(M) + 2
    sv = np.ones(M, bool); sv[:2] = False
    for p in range(2, int(M ** .5) + 1):
        if sv[p]: sv[p * p::p] = False
    ps = np.nonzero(sv)[0]
    ns, cs = [], []
    ks = np.arange(kmax + 1)
    for p in ps:
        p = int(p); lp = math.log(p)
        if p == 2:
            q, j = 2, 1
            while q < M: ns.append(q); cs.append(lp * np.cos(np.pi * ks * j)); q *= 2; j += 1
        elif p % 4 == 1:
            # p = a^2 + b^2 (Cornacchia via sqrt of -1 mod p)
            x = pow(next(g for g in range(2, p) if pow(g, (p - 1) // 2, p) == p - 1), (p - 1) // 4, p)
            a, b = p, x
            while b * b > p: a, b = b, a % b
            c = int(math.isqrt(p - b * b)); th = math.atan2(c, b)
            q, j = p, 1
            while q < M: ns.append(q); cs.append(2 * lp * np.cos(4 * ks * j * th)); q *= p; j += 1
        else:
            q, j = p * p, 1
            while q < M: ns.append(q); cs.append(2 * lp * np.ones(kmax + 1)); q *= p * p; j += 1
    o = np.argsort(ns); n = np.array(ns, float)[o]; c = np.array(cs)[o]
    return np.log(n), c / np.sqrt(n)[:, None]

def hhat(r, w, T):
    a = np.pi / w
    h0 = lambda y: w * (np.sinc(y * w / np.pi) + 0.5 * np.sinc((y + a) * w / np.pi) + 0.5 * np.sinc((y - a) * w / np.pi))
    return h0(r) if T == 0 else 0.5 * (h0(r + T) + h0(r - T))

def arch(xs, w, T, k):
    r = np.linspace(0, T + 600 / w, 400001)
    base = hhat(r, w, T) ** 2 * 2 * np.real(psi(0.5 + 2 * abs(k) + 1j * r))
    return np.array([np.trapezoid(base * np.cos(x * r), r) / np.pi for x in xs])   # (1/2pi)*2*int_0^inf

def build(x, w, T, k, LN, WT):
    x = np.sort(np.asarray(x, float)); n = len(x); dl = x[:, None] - x[None, :]
    G = P.K(dl.ravel(), w, T).reshape(n, n)
    ud, inv = np.unique(np.round(np.abs(dl), 12), return_inverse=True)
    ar = arch(ud, w, T, k)
    pr = np.zeros(len(ud)); wt = WT[:, k]
    for i, s in enumerate(ud):
        a = np.searchsorted(LN, s - 2 * w); b = np.searchsorted(LN, s + 2 * w, 'right')
        acc = np.sum(wt[a:b] * P.K(LN[a:b] - s, w, T))
        if s < 2 * w:
            b2 = np.searchsorted(LN, 2 * w - s, 'right'); acc += np.sum(wt[:b2] * P.K(LN[:b2] + s, w, T))
        pr[i] = -acc
    Q = ar[inv].reshape(n, n) - 2 * math.log(math.pi) * G + pr[inv].reshape(n, n)
    if k == 0:
        A, B = P.AB(w, T); Q = Q + A * B * (np.exp(-dl / 2) + np.exp(dl / 2))
    return (Q + Q.T) / 2, G
