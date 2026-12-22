import sys, math, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside, zside
Z = zside.Z[:12]
def ground(P, m):
    L = 0.5*math.log(P); w = 2*L/(m + 1); x = np.linspace(-L + w, L - w, m)
    Q, G = pside.build(x, w, 0.0)
    ev, V = la.eigh(Q, G); c = V[:, 0]
    return x, w, c, ev, Q, G
def transform(x, w, c, t):
    zs = 1j*np.asarray(t); M = np.exp(np.outer(x, zs))*zside.bhat(zs, w, 0.0)[None, :]
    return c @ M
def zeros_of(x, w, c, tmax=40):
    t = np.linspace(0.5, tmax, 40000); F = transform(x, w, c, t)
    ph = np.angle(F[np.argmax(abs(F))]); R = np.real(F*np.exp(-1j*ph))
    s = np.nonzero(np.sign(R[:-1]) != np.sign(R[1:]))[0]
    return np.array([t[k] - R[k]*(t[k+1]-t[k])/(R[k+1]-R[k]) for k in s]), float(np.max(np.abs(np.imag(F*np.exp(-1j*ph))))/np.max(np.abs(R)))
out = {}
for P in (13, 29, 53):
    for m in (24, 40):
        x, w, c, ev, Q, G = ground(P, m)
        zz, imr = zeros_of(x, w, c)
        k = min(len(zz), 6); err = [float(np.min(np.abs(zz - z))) for z in Z[:6]]
        out[f'P{P}_m{m}'] = dict(lam0=float(ev[0]), lam1=float(ev[1]), zeros=zz[:8].tolist(), err_first6=err, imag_ratio=imr)
        print(f"primes <= {P}, {m} bumps: lowest eigenvalue {ev[0]:.3e} (next {ev[1]:.3e}); transform zeros {np.round(zz[:6],3)}; distance to zeta's first 6: {np.round(err,3)}", flush=True)
json.dump(out, open('ground.json', 'w'), indent=1)
