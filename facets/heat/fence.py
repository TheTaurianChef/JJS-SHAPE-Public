# Control: perfectly even zeros (every zero exactly in its slot). Same facets, same test.
import numpy as np, json
from scipy.special import loggamma
exec(open('heatfacets.py').read().split("w = 1.0; out = {}")[0])
Ns = lambda x: (np.imag(loggamma(0.25 + 0.5j*x)) - 0.5*x*np.log(np.pi))/np.pi + 1
tg = np.linspace(5, 2100, 2000001); Ng = Ns(tg)
fence = np.interp(np.arange(1, 1501) - 0.5, Ng, tg)
w = 1.0; rng = np.random.default_rng(9); R, D, C = [], [], []
for T in np.arange(300, 1601, 50.0):
    n = int(round(design.count_in_window(T, w))) + 1
    x = design.designed_positions(n, w, rng); S = zside.whiten(zside.gram([(x, T)], w))
    Q = Qline(fence, x, w, T); e = eig(Q, S); g = fence[np.argmin(abs(fence - T))]
    dc = dcrit(Q, g, x, w, T, S); R.append(e[0]/e.mean())
    if dc: D.append(dc); C.append(e[0]/e.mean()/dc**2)
print(f'perfect slots: relative room median {np.median(R):.3f} (weakest {np.min(R):.4f}) | heard at d >= {np.median(D):.3f} ({len(D)}/{len(R)}) | room/d^2 {np.median(C):.2f}')
json.dump(dict(room=float(np.median(R)), weakest=float(np.min(R)), d=float(np.median(D)), ratio=float(np.median(C))), open('fence.json', 'w'))
