# The extra room only helps if the snowflake still HEARS an off-line zeta zero. Plant zeta's zero nearest T at 1/2 + d;
# find the smallest d that drives the room negative, for zeta's form alone and for the snowflake's (zeta + cousin).
# Also: relative room = room / mean eigenvalue (the margin against the facet's own size).
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import zside, design
ZZ = zside.Z; LZ = np.load('lzeros.npy')
def V(zs, x, w, T): return np.exp(np.outer(x - x.mean(), zs))*zside.bhat(zs, w, T)[None, :]
def Qline(zeros, x, w, T):
    M = V(1j*zeros, x, w, T); Q = 2*np.real(M @ M.conj().T); return (Q + Q.T)/2
def Qplant(g, d, x, w, T):  # replace the on-line pair +-g by the four points +-d +- ig
    Q = -Qline(np.array([g]), x, w, T)
    for z in (d + 1j*g, -d + 1j*g, d - 1j*g, -d - 1j*g):
        a = V(np.array([z]), x, w, T)[:, 0]; b = V(np.array([-z]), x, w, T)[:, 0]; Q += np.real(np.outer(a, b))
    return (Q + Q.T)/2
def eig(Q, S): return la.eigvalsh(S.T @ Q @ S)
def dcrit(Qbase, g, x, w, T, S, hi=0.45):
    r = lambda d: eig(Qbase + Qplant(g, d, x, w, T), S)[0]
    if r(hi) >= 0: return None
    lo = 1e-4
    for _ in range(26):
        m = (lo + hi)/2
        if r(m) < 0: hi = m
        else: lo = m
    return hi
rng = np.random.default_rng(3); w = 1.0; rows = []
NL = lambda T: T/(2*np.pi)*np.log(3*T/(2*np.pi*np.e))
for T in np.arange(40, 171, 10.0):
    cz = design.count_in_window(T, w); cl = NL(T + np.pi/w) - NL(T - np.pi/w)
    for kind, n in [('zeta-sized', int(round(cz)) + 1), ('snowflake-sized', int(round(cz + cl)) + 1)]:
        x = design.designed_positions(n, w, rng); S = zside.whiten(zside.gram([(x, T)], w))
        Qz, Ql = Qline(ZZ, x, w, T), Qline(LZ, x, w, T); Qk = Qz + Ql
        g = ZZ[np.argmin(abs(ZZ - T))]
        ez, ek = eig(Qz, S), eig(Qk, S)
        dz, dk = dcrit(Qz, g, x, w, T, S), dcrit(Qk, g, x, w, T, S)
        rows.append(dict(T=float(T), kind=kind, n=n, rel_zeta=float(ez[0]/ez.mean()), rel_K=float(ek[0]/ek.mean()), d_zeta=dz, d_K=dk))
        f = lambda v: '  none' if v is None else f'{v:.4f}'
        print(f'T {T:4.0f} {kind:15s} n={n}: relative room zeta {ez[0]/ez.mean():.3f}, snowflake {ek[0]/ek.mean():.3f} | '
              f'off-line zeta zero heard at d >= zeta {f(dz)}, snowflake {f(dk)}', flush=True)
json.dump(rows, open('hear.json', 'w'), indent=1)
