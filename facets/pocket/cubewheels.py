"""Jason's prime wheels: prime p turns at speed p^3 * theta(t), theta = Riemann-Siegel theta.
W(t) = sum_{p<=N} p^-1/2 exp(i p^3 theta(t)). Compare at true zeros vs random heights vs Gram points.
Controls: standard wheels t*log p; random integers of the same size as p^3."""
import numpy as np, json, sys
from math import pi
z = np.load('data/zeros1500.npy'); z = z[z > 20]
def theta(t):
    t = np.asarray(t, float)
    return t/2*np.log(t/(2*pi)) - t/2 - pi/8 + 1/(48*t) + 7/(5760*t**3)
def primes(n):
    s = np.ones(n+1, bool); s[:2] = 0
    for i in range(2, int(n**.5)+1):
        if s[i]: s[i*i::i] = 0
    return np.nonzero(s)[0]
rng = np.random.default_rng(1)
T = rng.uniform(z.min(), z.max(), 20000)
# Gram points in the same range
from scipy.optimize import brentq
ns = np.arange(int(theta(z.min())/pi)+1, int(theta(z.max())/pi))
gram = np.array([brentq(lambda t: theta(t)-n*pi, 10, 3000) for n in ns])
def W(t, speeds, w, mode):
    t = np.asarray(t)[:, None]
    ph = speeds[None, :] * (theta(t) if mode == 'theta' else np.log(t*0+1)*0 + t)
    return (w[None, :] * np.exp(1j*ph)).sum(1)
def stats(name, f):
    a, b, g = f(z), f(T), f(gram)
    # z-score of mean Re W at zeros vs random heights
    zs = (a.real.mean() - b.real.mean()) / (b.real.std()/np.sqrt(len(a)))
    quiet = (np.abs(a).mean() - np.abs(b).mean()) / (np.abs(b).std()/np.sqrt(len(a)))
    return dict(name=name, ReW_zeros=a.real.mean(), ReW_random=b.real.mean(), ReW_gram=g.real.mean(),
                z_dip=zs, absW_zeros=np.abs(a).mean(), absW_random=np.abs(b).mean(), z_quiet=quiet)
out = []
for N in (100, 1000):
    p = primes(N).astype(float); w = p**-0.5
    out.append(stats(f'Jason p^3*theta, p<={N}', lambda t: W(t, p**3, w, 'theta')))
    out.append(stats(f'Jason p^3*theta, odd p only, p<={N}', lambda t: W(t, p[1:]**3, w[1:], 'theta')))
    out.append(stats(f'Standard t*log p, p<={N}', lambda t: W(t, np.log(p), w, 't')))
    fake = rng.integers(2, 2*N**3, len(p)).astype(float)  # random speeds, same size range
    out.append(stats(f'Random integer speeds ~p^3, N={N}', lambda t: W(t, fake, w, 'theta')))
# sign-alternation check at zeros: is Re W(gamma_n) tied to n parity (Gram structure)?
p = primes(100).astype(float); w = p**-0.5
a = W(z, p[1:]**3, w[1:], 'theta').real
n_of_zero = np.round(theta(z)/pi).astype(int)
par = np.corrcoef(a, (-1.0)**n_of_zero)[0, 1]
out.append(dict(name='corr(odd-prime Re W at zeros, (-1)^n of nearest Gram index)', value=par))
for o in out:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()})
json.dump(out, open('experiments/cubewheels.json', 'w'), indent=1, default=float)
