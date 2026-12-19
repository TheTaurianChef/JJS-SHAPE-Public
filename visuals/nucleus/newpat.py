import json, numpy as np
from iching import hexa, NM
from primes_hex_lib import counts, zprofile, TAB
P = json.load(open("primes_hex.json")); pz = np.array(P["pz"]); zz = np.array(P["zz"])
bits = {hexa([(x >> i) & 1 for i in range(6)]): [(x >> i) & 1 for i in range(6)] for x in range(64)}
def runs(b, v): m = c = 0
def longest(b, v):
    m = c = 0
    for t in b: c = c + 1 if t == v else 0; m = max(m, c)
    return m
F = {k: dict(sw=sum(b[i] != b[i+1] for i in range(5)), ones=sum(b), r0=longest(b, 0), r1=longest(b, 1)) for k, b in bits.items()}
ks = np.arange(1, 65)
X = np.array([[1, F[k]['sw'], F[k]['ones'], F[k]['r0'], F[k]['r1']] for k in ks], float)
for nm, y in [("zeros", zz[1:]), ("primes", pz[1:])]:
    c, *_ = np.linalg.lstsq(X, y, rcond=None); r2 = 1 - np.var(y - X @ c) / np.var(y)
    r2sw = np.corrcoef(X[:, 1], y)[0, 1] ** 2
    print(f"{nm}: switches alone explain {r2sw:.0%}; switches+solid count+longest tight run+longest wide run explain {r2:.0%}; coefs sw {c[1]:+.2f} ones {c[2]:+.2f} r0 {c[3]:+.2f} r1 {c[4]:+.2f}")
# residual after the line
m, c0 = np.polyfit(zz[1:], pz[1:], 1); res = pz[1:] - (m * zz[1:] + c0)
print("biggest gaps from the line (primes like more than the line says):", [(NM[k-1], bits[k], round(float(res[k-1]))) for k in ks[np.argsort(-res)][:5]])
print("(primes like less than the line says):", [(NM[k-1], bits[k], round(float(res[k-1]))) for k in ks[np.argsort(res)][:5]])
print("residual vs features:", {f: round(float(np.corrcoef([F[k][f] for k in ks], res)[0, 1]), 2) for f in ['sw', 'ones', 'r0', 'r1']})
# isolated wide gap among tight ones: exactly one 1
iso = [k for k in ks if F[k]['ones'] == 1]; print("hexagrams with a single wide gap:", [(NM[k-1], round(float(pz[k])), round(float(zz[k]), 1)) for k in iso])
# (b) time reversal: hexagram vs upside-down twin
rev = {k: hexa(bits[k][::-1]) for k in ks}
pairs = [(k, rev[k]) for k in ks if rev[k] > k]
for nm, z in [("primes", pz), ("zeros", zz)]:
    d = [z[a] - z[b] for a, b in pairs]; print(f"{nm}: {len(pairs)} upside-down pairs, mean |difference| in z {np.mean(np.abs(d)):.2f}, max {np.max(np.abs(d)):.1f}", [(NM[a-1], NM[b-1], round(float(z[a] - z[b]), 1)) for a, b in pairs if abs(z[a] - z[b]) > 4])
