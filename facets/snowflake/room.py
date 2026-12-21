# Does the snowflake give zeta's facets free room?  The snowflake's zeta is zeta(s) * L(s, chi_-3), so its Weil form is
# the SUM of the two forms: Q_K = Q_zeta + Q_L. Zero side, same facets, heights 40..170 (zeros: zeta to 1,981, L to 240).
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import zside, design
ZZ = zside.Z; LZ = np.load('lzeros.npy')
def Qfrom(zeros, x, w, T):
    zs = 1j*zeros; V = np.exp(np.outer(x - x.mean(), zs))*zside.bhat(zs, w, T)[None, :]
    Q = 2*np.real(V @ V.conj().T); return (Q + Q.T)/2
def room(Q, S): return float(la.eigvalsh(S.T @ Q @ S)[0])
rng = np.random.default_rng(3); w = 1.0; rows = []
NL = lambda T: T/(2*np.pi)*np.log(3*T/(2*np.pi*np.e))
for T in np.arange(40, 171, 10.0):
    for kind in ['zeta-sized', 'snowflake-sized']:
        cz = design.count_in_window(T, w); cl = NL(T + np.pi/w) - NL(T - np.pi/w)
        n = int(round(cz)) + 1 if kind == 'zeta-sized' else int(round(cz + cl)) + 1
        x = design.designed_positions(n, w, rng)
        S = zside.whiten(zside.gram([(x, T)], w))
        Qz, Ql = Qfrom(ZZ, x, w, T), Qfrom(LZ, x, w, T)
        rz, rl, rk = room(Qz, S), room(Ql, S), room(Qz + Ql, S)
        rows.append(dict(T=float(T), kind=kind, n=n, zeta=rz, L=rl, K=rk))
        print(f'T {T:5.0f} {kind:15s} n={n:2d}: room zeta {rz:9.4f} | cousin {rl:9.4f} | snowflake {rk:9.4f} | '
              f'snowflake - zeta {rk - rz:+.4f} | Weyl floor (zeta+cousin) {rz + rl:9.4f}', flush=True)
json.dump(rows, open('room.json', 'w'), indent=1)
z = [r for r in rows if r['kind'] == 'zeta-sized']; s = [r for r in rows if r['kind'] == 'snowflake-sized']
print('zeta-sized facets: snowflake room / zeta room median', round(float(np.median([r['K']/max(r['zeta'],1e-12) for r in z])), 2))
print('snowflake-sized facets: zeta room alone median', round(float(np.median([r['zeta'] for r in s])), 5), '| snowflake', round(float(np.median([r['K'] for r in s])), 4))
