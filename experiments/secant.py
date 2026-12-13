"""sec(theta(x)/sqrt x), theta(x) = sum_{p<=x} log p, for x up to 10^7, and what is left after the known part.
theta(x)/sqrt x = sqrt x + r(x),  r(x) = (theta(x) - x)/sqrt x  (the debt in the gaps, normalised)
 1. secant: poles crossed, share of x with |sec| > 10, and how far the leftover r moves the phase
 2. the leftover r: mean, spread, range; and its frequencies in log x (Fourier) against the zeta zeros
Usage: python3 secant.py"""
import numpy as np, math
X = 10**7
sv = np.ones(X + 1, bool); sv[:2] = False
for p in range(2, int(X**.5) + 1):
    if sv[p]: sv[p*p::p] = False
th = np.cumsum(np.where(sv, np.log(np.arange(X + 1).clip(1)), 0.0))
x = np.arange(100, X + 1, 7, dtype=float); t = th[x.astype(int)]
arg = t/np.sqrt(x); r = (t - x)/np.sqrt(x); sec = 1/np.cos(arg)
poles = int(np.floor(arg[-1]/math.pi + .5) - np.floor(arg[0]/math.pi + .5))
print(f"1. sec(theta(x)/sqrt x) for 100 <= x <= 10^7: crosses {poles} poles; |sec| > 10 at {np.mean(np.abs(sec) > 10)*100:.1f}% of x "
      f"(an evenly spread phase gives {100*(1 - 2/math.pi*math.acos(1/10)):.1f}%)")
print(f"   the known part sqrt x moves the phase by {math.sqrt(X):.0f} radians in all; the leftover r moves it by at most {np.abs(r).max():.2f}")
print(f"2. leftover r(x) = (theta(x) - x)/sqrt x: mean {r.mean():+.3f}, sd {r.std():.3f}, range {r.min():+.3f} .. {r.max():+.3f}")
print("   (the mean near -1 is the prime squares: theta = psi - sqrt x - ...; psi - x normalised has mean about 0)")
u0, u1, Nu = math.log(1000), math.log(X), 1 << 15
u = np.linspace(u0, u1, Nu); xs = np.exp(u).astype(int); ru = (th[xs] - xs)/np.sqrt(xs)
ru = (ru - ru.mean())*np.hanning(Nu)
del sv; g = np.linspace(1, 60, 6000); F = np.concatenate([np.abs(np.exp(-1j*np.outer(g[i:i+200], u)) @ ru) for i in range(0, len(g), 200)])
pk = [i for i in range(1, len(g) - 1) if F[i] > F[i-1] and F[i] > F[i+1] and F[i] > 0.25*F.max()]
zeros = [14.1347, 21.0220, 25.0109, 30.4249, 32.9351, 37.5862, 40.9187, 43.3271, 48.0052, 49.7738, 52.9703, 56.4462, 59.3470]
print("   strongest frequencies in log x of the leftover, against the zeta zeros:")
for i in sorted(pk, key=lambda i: -F[i])[:8]:
    z = min(zeros, key=lambda z: abs(z - g[i])); print(f"     frequency {g[i]:6.2f}   strength {F[i]/F.max():.2f}   nearest zero {z:.3f}  (off by {abs(z-g[i]):.2f})")
