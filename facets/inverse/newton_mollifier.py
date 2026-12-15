"""Chaining inverses (2026-12-15, Jason Viera Sr.: "create a different chain, like the theta lifts, but with the inverse").
Mollifier M0 ~ 1/zeta: M0(s) = sum_{n<=y} mu(n) P(log(y/n)/log y) n^(-s), P(u) = u (Levinson-Conrey shape).
Newton chain for the inverse: M_{k+1} = M_k (2 - zeta M_k). Then the leftover E_k = 1 - zeta M_k obeys E_{k+1} = E_k^2
EXACTLY, point by point. So the chain converges where |E_0| < 1, blows up where |E_0| > 1, and stays at 1 at every zero.
Length cost: M_k is a Dirichlet polynomial of length ~ y^(2^k) T^(2^k - 1) (each step multiplies by zeta, length ~ T).
Measured on the critical line, t in [1000, 1050], with exact zeta values.  Usage: python3 newton_mollifier.py"""
import json, numpy as np, mpmath as mp
mp.mp.dps = 20
T0, T1, npts = 1000.0, 1050.0, 2501
t = np.linspace(T0, T1, npts)
zt = np.array([complex(mp.zeta(0.5 + 1j*x)) for x in t])
def mobius(N):
    mu = np.ones(N+1, int); mu[0] = 0; isp = np.ones(N+1, bool)
    for p in range(2, N+1):
        if isp[p]:
            isp[2*p::p] = False; mu[p::p] *= -1; mu[p*p::p*p] = 0
    return mu
out = []
for theta in (0.3, 0.5, 4/7):
    y = T0**theta; n = np.arange(1, int(y)+1); mu = mobius(int(y))[1:]
    c = mu*np.log(y/n)/np.log(y)
    M0 = np.exp(-np.outer(0.5 + 1j*t, np.log(n))) @ c
    E0 = 1 - zt*M0
    a = np.abs(E0)
    row = dict(theta=theta, y=y, mean_E0_sq=float(np.mean(a**2)), frac_converge=float(np.mean(a < 1)),
               frac_diverge=float(np.mean(a > 1)))
    for k in (1, 2, 3):
        Ek = a**(2**k)
        row[f'median_E{k}'] = float(np.median(Ek))
        row[f'mean_E{k}_sq'] = float(np.mean(np.minimum(Ek, 1e12)**2))
        row[f'length_exponent_{k}'] = float(theta*2**k + (2**k - 1))   # log(length)/log T
    out.append(row)
    print(f"mollifier length T^{theta:.2f} (y = {y:.0f}): mean |1 - zeta M|^2 = {row['mean_E0_sq']:.3f}; "
          f"|1 - zeta M| < 1 on {100*row['frac_converge']:.1f}% of the line, > 1 on {100*row['frac_diverge']:.1f}%", flush=True)
    for k in (1, 2, 3):
        print(f"   Newton step {k}: leftover median {row[f'median_E{k}']:.2e}, mean square {row[f'mean_E{k}_sq']:.2e}, "
              f"polynomial length T^{row[f'length_exponent_{k}']:.1f}", flush=True)
# behaviour at the zeros
Z = np.load('../../data/zeros1500.npy'); z = Z[(Z > T0) & (Z < T1)]
print(f"at the {len(z)} zeros in the window, zeta = 0 so the leftover is exactly 1 at every step (a fixed point)")
json.dump(out, open('newton_mollifier.json', 'w'), indent=1)
