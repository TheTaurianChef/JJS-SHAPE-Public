# Zeta-sized facets on the zeros of H_t (zero side): room, hearing of a planted off-line zero, room/d^2, as the dial turns.
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import zside, design
exec(open('heat.py').read().split("mid = slice")[0])        # vel, flow
def V(zs, x, w, T): return np.exp(np.outer(x - x.mean(), zs))*zside.bhat(zs, w, T)[None, :]
def Qline(zeros, x, w, T):
    M = V(1j*zeros, x, w, T); Q = 2*np.real(M @ M.conj().T); return (Q + Q.T)/2
def Qplant(g, d, x, w, T):
    Q = -Qline(np.array([g]), x, w, T)
    for z in (d + 1j*g, -d + 1j*g, d - 1j*g, -d - 1j*g):
        a = V(np.array([z]), x, w, T)[:, 0]; b = V(np.array([-z]), x, w, T)[:, 0]; Q += np.real(np.outer(a, b))
    return (Q + Q.T)/2
def eig(Q, S): return la.eigvalsh(S.T @ Q @ S)
def dcrit(Qb, g, x, w, T, S, hi=0.45):
    r = lambda dd: eig(Qb + Qplant(g, dd, x, w, T), S)[0]
    if r(hi) >= 0: return None
    lo = 1e-4
    for _ in range(24):
        m = (lo + hi)/2
        if r(m) < 0: hi = m
        else: lo = m
    return hi
w = 1.0; out = {}
for tt in [-0.01, 0.0, 0.05, 0.1, 0.2, 0.4]:
    Zt = flow(tt, 0.0005 if tt < 0 else 0.002)[0] if tt else Z0
    rng = np.random.default_rng(9); R, D, C = [], [], []
    for T in np.arange(300, 1601, 50.0):
        n = int(round(design.count_in_window(T, w))) + 1
        x = design.designed_positions(n, w, rng); S = zside.whiten(zside.gram([(x, T)], w))
        Q = Qline(Zt, x, w, T); e = eig(Q, S); g = Zt[np.argmin(abs(Zt - T))]
        dc = dcrit(Q, g, x, w, T, S); R.append(e[0]/e.mean())
        if dc: D.append(dc); C.append(e[0]/e.mean()/dc**2)
    out[tt] = dict(room=float(np.median(R)), weakest=float(np.min(R)), d=float(np.median(D)), ratio=float(np.median(C)), n=len(R), heard=len(D))
    print(f't = {tt:5.2f}: relative room median {np.median(R):.3f} (weakest {np.min(R):.4f}) | off-line zero heard at d >= {np.median(D):.3f} '
          f'({len(D)}/{len(R)} heard) | room/d^2 {np.median(C):.2f}', flush=True)
json.dump(out, open('heatfacets.json', 'w'), indent=1)
