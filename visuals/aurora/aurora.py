import numpy as np, json
lam = np.array([337.1, 357.7, 380.5, 391.4, 427.8, 470.9, 486.1, 557.7, 630.0, 636.4, 656.3, 777.4, 844.6])
E = np.sort(1239.84/lam)                  # photon energy in eV
Z = np.load('../../data/zeros1500.npy')
rng = np.random.default_rng(5)
def rbar(x):
    s = np.diff(np.sort(x)); r = np.minimum(s[1:], s[:-1])/np.maximum(s[1:], s[:-1]); return r.mean()
def gue(n, M=200):
    A = (rng.normal(size=(M, M)) + 1j*rng.normal(size=(M, M)))/2; H = (A + A.conj().T)/2
    e = np.linalg.eigvalsh(H); m = M//2; return e[m-n//2:m-n//2+n]
n = len(E)
ra = rbar(E); rz = rbar(Z[:n]); rz_many = rbar(Z)
P = [rbar(np.cumsum(rng.exponential(1, n))) for _ in range(4000)]
G = [rbar(gue(n)) for _ in range(1500)]
print(f'<r> aurora {ra:.3f} | zeros first {n}: {rz:.3f} | zeros 1500: {rz_many:.3f}')
print(f'13-line barcodes: Poisson {np.mean(P):.3f} (90% range {np.quantile(P,.05):.2f}-{np.quantile(P,.95):.2f}); GUE {np.mean(G):.3f} ({np.quantile(G,.05):.2f}-{np.quantile(G,.95):.2f})')
print(f'P(Poisson 13 lines >= aurora) {np.mean(np.array(P) >= ra):.2f}; P(GUE <= aurora) {np.mean(np.array(G) <= ra):.2f}')
# best straight-line fit of each barcode onto the first 13 zeros (stretch + shift, least squares on sorted order)
def fitmiss(x):
    x = np.sort(x); A = np.vstack([x, np.ones(n)]).T; c, *_ = np.linalg.lstsq(A, Z[:n], rcond=None)
    y = A@c; return float(np.sqrt(np.mean((y - Z[:n])**2))), y
ma, ya = fitmiss(E)
mp = [fitmiss(np.cumsum(rng.exponential(1, n)))[0] for _ in range(4000)]
mg = [fitmiss(gue(n))[0] for _ in range(1500)]
print(f'fit onto first 13 zeros, RMS miss: aurora {ma:.2f} | random median {np.median(mp):.2f} | GUE median {np.median(mg):.2f}')
print(f'share of random barcodes fitting better than aurora {np.mean(np.array(mp) < ma):.2f}; GUE {np.mean(np.array(mg) < ma):.2f}')
mean_gap = np.mean(np.diff(Z[:n])); print('mean zero gap there', round(mean_gap, 2))
json.dump(dict(lam=lam.tolist(), E=E.tolist(), ra=ra, rz=rz, rz1500=rz_many, P=[float(np.mean(P)), float(np.quantile(P,.05)), float(np.quantile(P,.95))],
               G=[float(np.mean(G)), float(np.quantile(G,.05)), float(np.quantile(G,.95))], pP=float(np.mean(np.array(P) >= ra)), pG=float(np.mean(np.array(G) <= ra)),
               miss=ma, ya=ya.tolist(), z13=Z[:n].tolist(), mp=float(np.median(mp)), mg=float(np.median(mg)),
               better_rand=float(np.mean(np.array(mp) < ma)), better_gue=float(np.mean(np.array(mg) < ma))), open('aurora.json', 'w'))
