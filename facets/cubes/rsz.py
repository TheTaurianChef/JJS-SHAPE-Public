"""Fast vectorised Hardy Z(t) by the Riemann-Siegel formula with Gabcke's C0, C1 correction series (z = 1 - 2p)."""
import numpy as np
A0 = [0.38268343236, 0.43724046807, 0.13237657548, -0.01360502604, -0.01356762197, -0.00162372532, 0.00029705353,
      0.00007943300, 0.00000046556, -0.00000143272, -0.00000010354, 0.00000001235, 0.00000000178]
A1 = [-0.02682510262, 0.01378477342, 0.03849125048, 0.00987106629, -0.00331075976, -0.00146478085, -0.00001320794,
      0.00005922748, 0.00000598024, -0.00000096413, -0.00000018334]
def Z(t):
    t = np.asarray(t, float); a = np.sqrt(t / (2 * np.pi)); N = np.floor(a).astype(int); p = a - N
    th = t / 2 * np.log(t / (2 * np.pi)) - t / 2 - np.pi / 8 + 1 / (48 * t) + 7 / (5760 * t ** 3)
    Nmax = int(N.max()); n = np.arange(1, Nmax + 1, dtype=float); out = np.empty(len(t))
    for i in range(0, len(t), 400):
        tt = t[i:i+400]; mask = n[None, :] <= N[i:i+400, None]
        terms = np.cos(th[i:i+400, None] - tt[:, None] * np.log(n)[None, :]) / np.sqrt(n)[None, :]
        out[i:i+400] = 2 * np.sum(terms * mask, 1)
    z = 1 - 2 * p; z2 = z * z
    C0 = sum(c * z2 ** k for k, c in enumerate(A0)); C1 = sum(c * z * z2 ** k for k, c in enumerate(A1))
    sgn = np.where((N - 1) % 2 == 0, 1.0, -1.0)
    return out + sgn * (t / (2 * np.pi)) ** -0.25 * (C0 + C1 * (t / (2 * np.pi)) ** -0.5)
if __name__ == "__main__":
    import mpmath as mp
    for T in (1e3, 1e4, 1e5, 1e6, 1e7):
        ts = T + np.random.default_rng(0).uniform(0, 30, 40)
        f = Z(ts); s = np.array([float(mp.siegelz(x)) for x in ts])
        print(f"T={T:g}: max |fast - mpmath| = {np.max(np.abs(f - s)):.2e}  (typical |Z| {np.median(np.abs(s)):.2f})")
