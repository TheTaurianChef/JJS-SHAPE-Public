"""Z = the sum of the pair matrix squared (2026-12-15, Jason Viera Sr.: "add a value z to the growing pairs" ... "Z is the
sum of the matrix^2").
Montgomery's pair matrix at scale x = T^alpha:  M_jk = x^(i(g_j - g_k)) w(g_j - g_k),  w(u) = 4/(4 + u^2).
Sum of M's entries = (T log T / 2 pi) F(alpha)   (pair correlation).
Sum of M^2's entries = sum_{j,k,l} x^(i(g_j - g_k)) w(g_j - g_l) w(g_l - g_k): a sum over TRIPLES of zeros. So squaring
the pair matrix turns pair correlation into three-point correlation.
Split:  Z(alpha) = [pairs only: density x (w*w) kernel, w*w(u) = 16 pi/(16 + u^2)] + [three-point part].
Is the three-point part real structure? Compare with the same computation on Poisson points of the same density.
Zeros: the first 1500 (T = 1981).  Usage: python3 pair_squared.py"""
import json, numpy as np
Z0 = np.load('../../data/zeros1500.npy'); T = Z0.max()
def dens(t): return np.log(t/(2*np.pi))/(2*np.pi)
def unfolded_poisson(seed):
    rng = np.random.default_rng(seed); t, out = Z0.min(), []
    while t < T: t += rng.exponential(1/dens(t)); out.append(t)
    return np.array(out[:-1])
def run(g):
    d = g[:, None] - g[None, :]
    K = 4/(4 + d**2); K2 = K @ K
    rho = dens((g[:, None] + g[None, :])/2); P = rho*16*np.pi/(16 + d**2)
    norm = 2*np.pi/(T*np.log(T)); res = []
    for a in np.arange(0, 2.51, 0.05):
        v = np.exp(1j*a*np.log(T)*g)
        F = norm*np.real(v.conj() @ K @ v)
        Zs = norm*np.real(v.conj() @ K2 @ v); Zp = norm*np.real(v.conj() @ P @ v)
        res.append(dict(alpha=round(float(a), 2), F=float(F), Z=float(Zs), Z_pairs_only=float(Zp), three_point=float(Zs - Zp)))
    return res
out = dict(zeros=run(Z0), poisson=[run(unfolded_poisson(s)) for s in range(3)])
print(" alpha |  F(alpha) |  Z = sum M^2 | pairs-only part | three-point part | Poisson three-point (mean of 3)")
for i, r in enumerate(out['zeros']):
    if i % 4: continue
    pp = np.mean([p[i]['three_point'] for p in out['poisson']])
    print(f" {r['alpha']:4.2f}  | {r['F']:8.3f}  | {r['Z']:10.3f}  | {r['Z_pairs_only']:10.3f}      | {r['three_point']:10.3f}       | {pp:10.3f}")
json.dump(out, open('pair_squared.json', 'w'), indent=1)
