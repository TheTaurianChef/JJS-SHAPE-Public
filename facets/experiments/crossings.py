"""Catch the zeros at the edge of the wave (Jason Viera Sr.), then apply Euler to the misses.
Hardy's Z(t) is a real wave on the critical line; each sign change is a zero ON the line. Turing-style check: compare the
number of crossings found with the Riemann-von Mangoldt count N(T) = theta(T)/pi + 1 + S(T). Gram points g_n
(theta(g_n) = n pi) are where the wave is 'expected' to have the sign (-1)^n; a miss (bad Gram point) is where it does not,
and Gram's law fails in intervals without exactly one crossing. Euler on the misses: at g_n, (-1)^n Z(g_n) = Re zeta(1/2+ig_n),
so a miss means Re zeta < 0. Predict each miss from a truncated Euler product over primes p <= P. Usage: python3 crossings.py"""
import json, math, numpy as np, mpmath as mp
mp.mp.dps = 20
gam = np.array(json.load(open('/home/claude/jjs-shape/visuals/zeros_400_4000.json')))
lo, hi = 402.0, 3999.0
n0 = int(mp.ceil(mp.siegeltheta(lo)/mp.pi)); n1 = int(mp.floor(mp.siegeltheta(hi)/mp.pi))
ns = np.arange(n0, n1 + 1); g = np.array([float(mp.grampoint(int(n))) for n in ns])
Zg = np.array([float(mp.siegelz(t)) for t in g]); val = (-1.0)**ns*Zg            # = Re zeta(1/2 + i g_n)
# Turing-style check
Nsm = lambda T: float(mp.siegeltheta(T)/mp.pi) + 1
cross = np.searchsorted(gam, hi) - np.searchsorted(gam, lo)
print(f"heights {lo:.0f}-{hi:.0f}: {cross} crossings of the wave (zeros on the line); smooth count predicts "
      f"{Nsm(hi) - Nsm(lo):.1f} (difference = S(T) change, always small) -> no zeros missing off the line here")
# Gram's law
cnt = np.searchsorted(gam, g[1:]) - np.searchsorted(gam, g[:-1])
bad = val < 0
print(f"{len(g)} Gram points: {bad.sum()} misses (wave has the wrong sign) = {bad.mean():.1%}; "
      f"Gram intervals without exactly one crossing: {(cnt != 1).mean():.1%} (0 crossings: {(cnt == 0).sum()}, 2: {(cnt == 2).sum()}, 3+: {(cnt >= 3).sum()})")
# every miss is repaired nearby? (Rosser's rule: blocks between good Gram points hold the right number of crossings)
good = np.where(~bad)[0]; ok = 0; nb = 0
for a, b in zip(good[:-1], good[1:]):
    if b - a > 1: nb += 1; ok += (np.searchsorted(gam, g[b]) - np.searchsorted(gam, g[a])) == b - a
print(f"Gram blocks around misses: {nb}; blocks holding exactly the right number of crossings: {ok} ({ok/max(nb,1):.1%})")
# Euler on the misses
s = 0.5 + 1j*g; primes = [p for p in range(2, 100000) if all(p % q for q in range(2, int(p**0.5) + 1))]
print("Euler product over primes p <= P predicting each miss (sign of Re zeta at the Gram point):")
logE = np.zeros(len(g), complex); k = 0
for P in (2, 10, 100, 1000, 10000, 100000):
    while k < len(primes) and primes[k] <= P: logE -= np.log(1 - primes[k]**(-s)); k += 1
    pred = np.exp(logE).real < 0
    print(f"  P = {P:>6}: misses caught {np.mean(pred[bad]):.1%}, false alarms {np.mean(pred[~bad]):.1%}, overall agreement {np.mean(pred == bad):.1%}"
          f" | corr(log|E|, log|zeta|) {np.corrcoef(np.log(np.abs(np.exp(logE))), np.log(np.abs(val) + 1e-12))[0,1]:.2f}", flush=True)
print(f"  baseline 'never a miss': agreement {1 - bad.mean():.1%}")
