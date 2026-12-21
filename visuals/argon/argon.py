# Argon (Ar I) levels from the NIST Handbook table (argontable5), cm^-1 : J
import numpy as np, json
raw = """93143.7653:2, 93750.6031:1, 94553.6705:0, 95399.8329:1, 104102.1043:1, 107054.2773:0, 105462.7649:3, 105617.2753:2, 106087.2651:1, 106237.5571:2, 107131.7139:1, 107289.7054:2, 107496.4219:1, 108722.6247:0, 111667.771:0, 111818.033:1, 112138.929:2, 114147.737:1, 112750.158:4, 113020.360:3, 113425.969:2, 113716.560:3, 113468.478:2, 113643.265:1, 114640.997:2, 114821.944:3, 114805.140:2, 115366.871:1, 114861.640:0, 114975.024:1"""
lev = np.array(sorted(float(x.split(':')[0]) for x in raw.split(',')))
J = {float(x.split(':')[0]): int(x.split(':')[1]) for x in raw.split(',')}
n = len(lev); Z = np.load('../../data/zeros1500.npy'); rng = np.random.default_rng(18)
def rbar(x):
    s = np.diff(np.sort(x)); r = np.minimum(s[1:], s[:-1])/np.maximum(s[1:], s[:-1]); return r.mean()
def gue(k, M=200):
    A = (rng.normal(size=(M, M)) + 1j*rng.normal(size=(M, M)))/2; e = np.linalg.eigvalsh((A + A.conj().T)/2); m = M//2; return e[m-k//2:m-k//2+k]
def fitmiss(x, k):
    x = np.sort(x); A = np.vstack([x, np.ones(k)]).T; c, *_ = np.linalg.lstsq(A, Z[:k], rcond=None); y = A@c
    return float(np.sqrt(np.mean((y - Z[:k])**2))), y
ra = rbar(lev); P = np.array([rbar(np.cumsum(rng.exponential(1, n))) for _ in range(3000)]); G = np.array([rbar(gue(n)) for _ in range(1500)])
ma, ya = fitmiss(lev, n); mp = np.array([fitmiss(np.cumsum(rng.exponential(1, n)), n)[0] for _ in range(3000)]); mg = np.array([fitmiss(gue(n), n)[0] for _ in range(1500)])
gap = np.mean(np.diff(Z[:n]))
print(f'argon levels: {n}; <r> argon {ra:.3f} | zeros(first {n}) {rbar(Z[:n]):.3f} | random {P.mean():.3f} (90%: {np.quantile(P,.05):.2f}-{np.quantile(P,.95):.2f}) | GUE {G.mean():.3f} ({np.quantile(G,.05):.2f}-{np.quantile(G,.95):.2f})')
print(f'P(random >= argon) {np.mean(P >= ra):.2f}, P(GUE <= argon) {np.mean(G <= ra):.3f}')
print(f'fit onto first {n} zeros: argon miss {ma/gap:.2f} gaps | random median {np.median(mp)/gap:.2f} (share better {np.mean(mp < ma):.2f}) | GUE median {np.median(mg)/gap:.2f} (share better {np.mean(mg < ma):.2f})')
# by J: same-J levels only (one symmetry class)
for j in [1, 2]:
    x = np.array(sorted(l for l in lev if J[l] == j)); print(f'  J={j}: {len(x)} levels, <r> {rbar(x):.3f}')
json.dump(dict(lev=lev.tolist(), J=[J[l] for l in lev], ra=float(ra), rz=float(rbar(Z[:n])), P=[float(P.mean()), float(np.quantile(P,.05)), float(np.quantile(P,.95))],
               G=[float(G.mean()), float(np.quantile(G,.05)), float(np.quantile(G,.95))], pP=float(np.mean(P >= ra)), pG=float(np.mean(G <= ra)),
               miss=ma/gap, mp=float(np.median(mp)/gap), mg=float(np.median(mg)/gap), br=float(np.mean(mp < ma)), bg=float(np.mean(mg < ma)),
               ya=ya.tolist(), zk=Z[:n].tolist()), open('argon.json', 'w'))
