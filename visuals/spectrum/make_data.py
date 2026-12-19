"""Data for the 'zeros as a quantum spectrum' model (2026-12-19): first 300 zeta zeros (mpmath), a GUE (chaotic) and a Poisson (orderly)
spectrum with the same mean spacing, and a check that the prime-built (trace formula) density peaks at the zeros."""
import json, numpy as np, mpmath
mpmath.mp.dps = 20
Z = [float(mpmath.zetazero(n).imag) for n in range(1, 301)]
# unfold zeros: N(T) ~ T/2pi log(T/2pi e) + 7/8
unf = lambda T: T / (2 * np.pi) * np.log(T / (2 * np.pi * np.e)) + 7 / 8
uz = np.array([unf(t) for t in Z]); sz = np.diff(uz)
rng = np.random.default_rng(7); n = 600
A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); H = (A + A.conj().T) / 2
ev = np.sort(np.linalg.eigvalsh(H)); R = np.sqrt(2 * n)          # semicircle radius
F = lambda x: n * (0.5 + (x / R * np.sqrt(1 - (x / R) ** 2) + np.arcsin(x / R)) / np.pi)
ug = F(ev[150:450]); sg = np.diff(ug)
sp = rng.exponential(size=299)
# trace formula check, Gaussian smoothing sigma
def d_trace(E, P, sigma, sign=-1):
    ps = [p for p in range(2, P + 1) if all(p % q for q in range(2, int(p ** .5) + 1))]
    out = np.log(E / (2 * np.pi)) / (2 * np.pi)
    for p in ps:
        for m in range(1, 8):
            L = m * np.log(p)
            out = out + sign * (np.log(p) / p ** (m / 2)) * np.cos(E * L) * np.exp(-(L * sigma) ** 2 / 2) / np.pi
    return out
E = np.linspace(10, 80, 2000); sig = 0.35
true = sum(np.exp(-(E - g) ** 2 / (2 * sig ** 2)) / (sig * np.sqrt(2 * np.pi)) for g in Z if g < 90)
for P in (10, 50, 200, 1000):
    dt = d_trace(E, P, sig); c = np.corrcoef(dt, true)[0, 1]
    print(f"primes <= {P}: correlation of prime-built curve with the true zero density = {c:.3f}")
json.dump(dict(zeros=[round(z, 6) for z in Z], s_zeta=[round(x, 4) for x in sz], s_gue=[round(x, 4) for x in sg],
               s_poisson=[round(x, 4) for x in sp]), open("data.json", "w"))
print("mean spacings (should be ~1):", sz.mean().round(3), sg.mean().round(3), sp.mean().round(3))
print("first zeros:", Z[:5])
