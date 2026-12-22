import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside, design
exec(open('paper2.py').read().split("w = 1.0; rows = []")[0].split("import sys, json")[1].join(["import sys, json", ""]) if False else "")
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
orig = pside.primepowers
def eta(x, w, T):
    Q, G = pside.build(x, w, T)
    pside.primepowers = lambda M: (np.zeros(0), np.zeros(0)); P, _ = pside.build(x, w, T); pside.primepowers = orig
    Pi = P - Q; S1, S2 = white(G), white(G**2)
    e1 = la.eigvalsh(S1.T @ Q @ S1)[0]/la.norm(S1.T @ Pi @ S1, 2)
    e2 = la.eigvalsh(S2.T @ (Q**2) @ S2)[0]/la.norm(S2.T @ (2*Q*Pi) @ S2, 2)
    return float(e1), float(e2)
w = 1.0; rng = np.random.default_rng(21); rows = []
for T in np.arange(300, 1601, 100.0):
    es = []
    for c in (T - 0.5, T, T + 0.5):
        n = int(round(design.count_in_window(c, w))) + 1; x = design.designed_positions(n, w, rng); es.append(eta(x, w, c))
    one1, one2 = es[1]; tri1, tri2 = min(e[0] for e in es), min(e[1] for e in es)
    rows.append(dict(T=float(T), one1=one1, one2=one2, tri1=tri1, tri2=tri2))
    print(f'T {T:6.0f}: prime part may be wrong by  one plain {100*one1:5.1f}%  one squared {100*one2:5.1f}%  |  trio plain {100*tri1:5.1f}%  trio squared {100*tri2:5.1f}%', flush=True)
json.dump(rows, open('trio.json', 'w'), indent=1)
for key, lab in [('one1', 'one plain'), ('one2', 'one squared'), ('tri1', 'trio plain'), ('tri2', 'trio squared')]:
    v = np.array([r[key] for r in rows]); print(f'{lab:13s}: median {100*np.median(v):.1f}%, weakest {100*v.min():.1f}%')
