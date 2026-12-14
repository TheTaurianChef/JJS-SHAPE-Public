"""Can the prime-predicted misses raise the share of zeros proved on the line? (Jason Viera Sr.)
Levinson's method: the share of zeros on the line is at least  kappa >= 1 - (1/R) log c,
c = mean over t of |V(a+it) psi(a+it)|^2, V = zeta + zeta'/L (Q(x) = 1 - x), a = 1/2 - R/L, L = log(T/2pi).
psi is the mollifier that tames zeta. Levinson's: sum_{n<=y} mu(n) n^{-1/2-it} P(log(y/n)/log y), y = T^theta; the proof
needs y <= T^{4/7} (Conrey). Jason's: the Euler product that predicted the misses, inverted: prod_{p<=P}(1 - p^{-1/2-it}).
Here c is measured numerically on the window T = 2000-2300 (finite height, so the kappa values are indicative, not the
asymptotic theorem). The actual share of zeros on the line here is 100%. Usage: python3 levinson.py"""
import math, numpy as np, mpmath as mp
mp.mp.dps = 15; R = 1.3; T0, T1, dt = 2000.0, 2300.0, 0.05
L = math.log((T0 + T1)/2/(2*math.pi)); a = 0.5 - R/L; ts = np.arange(T0, T1, dt)
import os
if os.path.exists('levinson_cache.npz'): _c = np.load('levinson_cache.npz'); Z, Zd = _c['Z'], _c['Zd']
else:
    Z = np.array([complex(mp.zeta(a + 1j*t)) for t in ts]); Zd = np.array([complex(mp.zeta(a + 1j*t, derivative=1)) for t in ts]); np.savez('levinson_cache.npz', Z=Z, Zd=Zd)
V = Z + Zd/L
def mu(m):
    r, k = 1, 2
    while k*k <= m:
        if m % k == 0:
            m //= k
            if m % k == 0: return 0
            r = -r
        k += 1
    return -r if m > 1 else r
kap = lambda psi: 1 - math.log(np.mean(np.abs(V*psi)**2))/R
print(f"T = {T0:.0f}-{T1:.0f}, L = {L:.2f}, a = {a:.3f}, R = {R}")
print(f"  no mollifier: kappa {kap(np.ones(len(ts))):+.3f}")
for th in (0.3, 0.5, 4/7):
    y = ((T0 + T1)/2)**th; ns = np.arange(1, int(y) + 1); c = np.array([mu(int(n)) for n in ns])*ns**-0.5*np.log(y/ns)/math.log(y)
    psi = np.exp(-1j*np.outer(ts, np.log(ns))) @ c
    print(f"  Levinson mollifier, length T^{th:.2f} = {y:.0f}: kappa {kap(psi):+.3f}  (provable length)")
primes = [p for p in range(2, 3001) if all(p % q for q in range(2, int(p**0.5) + 1))]
for P in (5, 10, 20, 50, 200, 1000, 3000):
    ps = np.array([p for p in primes if p <= P], float)
    psi = np.exp(np.sum(np.log(1 - ps[None, :]**(-0.5 - 1j*ts[:, None])), axis=1))
    print(f"  Euler mollifier, primes <= {P:>4} (length 10^{np.sum(np.log10(ps)):.0f}): kappa {kap(psi):+.3f}", flush=True)
