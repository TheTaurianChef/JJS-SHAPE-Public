import mpmath as mp, itertools, numpy as np, json, sympy as sp
from sympy.combinatorics import Permutation
mp.mp.dps = 40
ps = list(sp.primerange(2, 24))[:9]
lg = [[(3*i + j + 1)*mp.log(ps[3*i + j]**3 + 1) for j in range(3)] for i in range(3)]   # box = e^{(s-1/2) * lg}
terms = []
for perm in itertools.permutations(range(3)):
    sgn = Permutation(list(perm)).signature()
    terms.append((sgn, sum(lg[i][perm[i]] for i in range(3))))
D = lambda s: mp.fsum(sg*mp.exp((s - mp.mpf(1)/2)*l) for sg, l in terms)
print("six permutation terms, log-sizes:", [round(float(l), 2) for _, l in terms])
print("check s = 3/2 gives the old determinant:", mp.nstr(D(mp.mpf(1.5)), 20))
# zeros: start Newton from a grid in the strip, keep distinct roots
roots = []
for t0 in np.arange(0.05, 60, 0.05):
    for s0 in (0.45, 0.5, 0.55):
        try: r = mp.findroot(D, mp.mpc(s0, t0), tol=1e-25, maxsteps=60)
        except Exception: continue
        if 0 <= r.imag <= 60 and abs(D(r))/max(mp.exp((r.real-0.5)*l) for _, l in terms) < 1e-25 and all(abs(r - q) > 1e-8 for q in roots): roots.append(r)
roots.sort(key=lambda z: float(z.imag))
re = np.array([float(z.real) for z in roots]); im = np.array([float(z.imag) for z in roots])
print(f"zeros found with 0 <= height <= 60: {len(roots)}")
print(f"real parts: min {re.min():.4f}, max {re.max():.4f}, mean {re.mean():.4f}; exactly 1/2 (to 1e-12): {int(np.sum(abs(re - 0.5) < 1e-12))}")
print("first heights:", np.round(im[:12], 3))
zz = [14.1347, 21.0220, 25.0109, 30.4249, 32.9351, 37.5862]
print("nearest box-zero to each of zeta's first 6 zeros (height distance):", [round(float(np.min(abs(im - z))), 3) for z in zz], "| mean spacing of box zeros:", round(float(np.mean(np.diff(im))), 3))
json.dump(dict(terms=[(int(a), float(b)) for a, b in terms], roots=[[float(z.real), float(z.imag)] for z in roots]), open('boxs.json', 'w'))
