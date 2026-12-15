"""Frobenius stand-ins for the facets (2026-12-15, Jason Viera Sr.: "Yes set it up").
Stepanov's free multiplicity comes from Frobenius (a^q = a at rational points, derivatives killed in q-th powers).
Test 1 -- shifting a facet by log p (the Euler-factor direction): on the zero side g^ -> g^(gamma)(1 - p^(-1/2 - i gamma)).
  Does any combination vanish automatically at the zeros? |1 - p^(-rho)| >= 1 - p^(-1/2) > 0 for every rho: never.
  Products over many p only approach 1/zeta (poles at zeros, not zeros); measured below.
Test 2 -- the one prime-built object that does vanish at every zero: zeta itself, via the Riemann-Siegel main sum
  Z_N(t) = 2 sum_{n<=N} n^(-1/2) cos(theta(t) - t log n), real for real t because of the functional equation (the mirror).
  Reach = log N. How short can it be and still vanish at the zeros? Measured at the zeros between 1500 and 1980.
Usage: python3 logp_shift.py"""
import json, numpy as np, mpmath as mp
zeros = np.load('../../data/zeros1500.npy').astype(float)
Z = zeros[(zeros > 1500) & (zeros < 1980)]
out = {}
# Test 1
P = [2, 3, 5, 7, 11, 13]
print("Test 1: Euler-factor shift. min over zeros of |1 - p^(-1/2 - i gamma)|, and of the product over p <= 13:")
prod = np.ones(len(Z), complex)
for p in P:
    f = 1 - p**(-0.5 - 1j*Z); prod *= f
    print(f"   p = {p:2d}: min {np.abs(f).min():.3f}  (floor 1 - p^-1/2 = {1-p**-0.5:.3f})")
print(f"   product over p <= 13: min |.| = {np.abs(prod).min():.3f}, median {np.median(np.abs(prod)):.3f}  -> no automatic zeros")
out['euler_min'] = float(np.abs(prod).min())
# Test 2
th = np.array([float(mp.siegeltheta(t)) for t in Z])
grid = np.linspace(1500, 1980, 4001); thg = np.array([float(mp.siegeltheta(t)) for t in grid])
def ZN(t, theta, N):
    n = np.arange(1, N+1)
    return 2*np.sum(n**-0.5 * np.cos(theta[:, None] - t[:, None]*np.log(n)), axis=1)
NRS = int(np.sqrt(1500/(2*np.pi)))
print(f"Test 2: Riemann-Siegel sum Z_N at the {len(Z)} zeros in (1500, 1980); Riemann-Siegel length there is N ~ {NRS}.")
print("   N   reach log N   (log N)/log T   rms Z_N at zeros / rms Z_N overall   sign changes / zeros")
rows = []
for N in (1, 2, 3, 5, 8, 12, NRS, 25, 40):
    at = ZN(Z, th, N); allv = ZN(grid, thg, N)
    ratio = np.sqrt(np.mean(at**2))/np.sqrt(np.mean(allv**2))
    sc = np.sum(np.sign(allv[1:]) != np.sign(allv[:-1]))
    rows.append(dict(N=N, ratio=float(ratio), sign_changes=int(sc)))
    print(f"  {N:3d}   {np.log(N):6.2f}        {np.log(N)/np.log(1740):5.2f}            {ratio:6.3f}                        {sc}/{len(Z)}")
out['riemann_siegel'] = rows
json.dump(out, open('logp_shift.json', 'w'), indent=1)
