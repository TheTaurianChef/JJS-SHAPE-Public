# The breathable air: nitrogen, oxygen, argon (NIST Handbook neutral-atom level tables), each and overlaid.
import numpy as np, json
N = [0.000, 19224.464, 19233.177, 28838.920, 28839.306, 83284.070, 83317.830, 83364.620, 86137.350, 86220.510, 88107.260, 88151.170, 88170.570, 93581.550, 94770.880, 94793.490, 94830.890, 94881.820, 95475.310, 95493.690, 95532.150, 96750.840, 96787.680, 96864.050, 97770.180, 97805.840, 99663.427, 99663.912, 103622.51, 103667.16, 103735.48, 104144.820, 104221.630, 104615.470, 104654.030, 104664.130, 104683.060, 104716.950, 104765.77, 104810.360, 104881.350]
O = [0.000, 158.265, 226.977, 15867.862, 33792.583, 73768.200, 76794.978, 86625.757, 86627.778, 86631.454, 88631.146, 88630.587, 88631.303, 95476.728, 96225.049, 97420.630, 97420.716, 97420.839, 97420.942, 97420.991, 97488.378, 97488.448, 97488.538]
A = [0.0] + sorted(json.load(open('argon.json'))['lev'])
S = {'nitrogen': np.sort(N), 'oxygen': np.sort(O), 'argon': np.sort(A)}
S['air (all three)'] = np.sort(np.concatenate([S['nitrogen'], S['oxygen'], S['argon']]))
Z = np.load('../../data/zeros1500.npy'); rng = np.random.default_rng(78)
def rbar(x):
    s = np.diff(np.sort(x)); ok = np.maximum(s[1:], s[:-1]) > 0
    r = np.minimum(s[1:], s[:-1])[ok]/np.maximum(s[1:], s[:-1])[ok]; return r.mean()
def gue(k, M=300):
    B = (rng.normal(size=(M, M)) + 1j*rng.normal(size=(M, M)))/2; e = np.linalg.eigvalsh((B + B.conj().T)/2); m = M//2; return e[m-k//2:m-k//2+k]
def fitmiss(x, k):
    x = np.sort(x); M_ = np.vstack([x, np.ones(k)]).T; c, *_ = np.linalg.lstsq(M_, Z[:k], rcond=None); y = M_@c
    return float(np.sqrt(np.mean((y - Z[:k])**2))/np.mean(np.diff(Z[:k]))), y
out = {}
for name, x in S.items():
    k = len(x); r = rbar(x); P = np.array([rbar(np.cumsum(rng.exponential(1, k))) for _ in range(1500)]); G = np.array([rbar(gue(k)) for _ in range(500)])
    m, y = fitmiss(x, k); mp = np.array([fitmiss(np.cumsum(rng.exponential(1, k)), k)[0] for _ in range(1500)])
    near = float(np.mean(np.diff(x) < 0.25*np.mean(np.diff(x))))
    print(f'{name:16s} {k:3d} levels | spacing score {r:.3f} (random {P.mean():.2f}, chaotic {G.mean():.2f}, zeros {rbar(Z[:k]):.2f}) | '
          f'near-collisions {near:.0%} | fit miss {m:.2f} gaps (random median {np.median(mp):.2f}, share better {np.mean(mp < m):.2f})')
    out[name] = dict(lev=x.tolist(), r=float(r), rP=float(P.mean()), rG=float(G.mean()), rz=float(rbar(Z[:k])), near=near, miss=m,
                     mp=float(np.median(mp)), better=float(np.mean(mp < m)), y=y.tolist(), z=Z[:k].tolist())
json.dump(out, open('air.json', 'w'))
