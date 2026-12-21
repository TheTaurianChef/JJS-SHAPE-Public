import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
w = 1.0; rng = np.random.default_rng(9); ds = np.linspace(0, 0.45, 19); rows = []
for T in np.arange(300, 1601, 50.0):
    n = int(round(design.count_in_window(T, w))) + 1; x = design.designed_positions(n, w, rng)
    G = zside.gram([(x, T)], w); S1, S2 = white(G), white(G**2); Q = Qline(Z0, x, w, T)
    i = np.argsort(abs(Z0 - T))[:2]; g1, g2 = Z0[i[0]], Z0[i[1]]
    P1 = {d: Qplant(g1, d, x, w, T) for d in ds[1:]}; P2 = {d: Qplant(g2, d, x, w, T) for d in ds[1:]}
    m1 = np.zeros((19, 19)); m2 = np.zeros((19, 19))
    for a, d1 in enumerate(ds):
        for b, d2 in enumerate(ds):
            Qq = Q + (P1[d1] if d1 else 0) + (P2[d2] if d2 else 0)
            m1[a, b] = la.eigvalsh(S1.T @ Qq @ S1)[0]; m2[a, b] = la.eigvalsh(S2.T @ (Qq**2) @ S2)[0]
    off = np.add.outer(ds > 0, ds > 0) > 0
    D = np.maximum.outer(ds, ds)
    def worst_unheard(m): u = (m >= 0) & off; return float(D[u].max()) if u.any() else 0.0
    single = lambda m: float(min([ds[a] for a in range(1, 19) if m[a, 0] < 0] or [np.inf]))
    fooled = int(((m1 < 0) & (m2 >= 0) & off).sum())
    r = dict(T=float(T), g=[float(g1), float(g2)], single1=single(m1), single2=single(m2), unheard1=worst_unheard(m1), unheard2=worst_unheard(m2), fooled=fooled)
    rows.append(r)
    print(f'T {T:6.0f}: one zero heard from d = {r["single1"]:.3f} (k=1), {r["single2"]:.3f} (k=2) | largest pair left unheard: '
          f'{r["unheard1"]:.3f} (k=1), {r["unheard2"]:.3f} (k=2) | patterns caught by k=1 but missed by k=2: {fooled}/360', flush=True)
json.dump(rows, open('twozero.json', 'w'), indent=1)
bad = [r for r in rows if r['unheard2'] > r['single2'] + 1e-9]
print('facets where some pair is missed beyond the one-zero threshold (k=2):', len(bad), '| (k=1):', sum(r['unheard1'] > r['single1'] + 1e-9 for r in rows))
print('total fooled patterns:', sum(r['fooled'] for r in rows), 'of', 360*len(rows))
