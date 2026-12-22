import sys, os, json, time, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '..')
import certify as C, design as D
from flint import arb, arb_mat
old = json.load(open('../tensorpower/pick.json'))
def sq(M):
    n = M.nrows(); R = arb_mat(n, n)
    for i in range(n):
        for j in range(n): R[i, j] = M[i, j]*M[i, j]
    return R
def best_cert(Q, G):
    r = C.float_room(Q, G)
    for f in (0.98, 0.9, 0.75, 0.5):
        rr = float(f'{f*r:.3g}')
        if rr > 0 and C.certify(Q, G, arb(rr)): return r, rr
    return r, None
w = 1.0; rng = np.random.default_rng(77); out = []
for ti, T in enumerate(np.arange(300, 1601, 100.0)):
    for mi, c in enumerate((T - 0.5, T, T + 0.5)):
        n = int(round(D.count_in_window(c, w))) + 1
        cands = [D.designed_positions(n, w, rng) for _ in range(4)]
        b = int(np.argmax(old[ti]['cands'][mi])); x = [float(v) for v in cands[b]]
        t = time.time(); Q, G = C.build(x, arb(w), arb(float(c)))
        r1, c1 = best_cert(Q, G); r2, c2 = best_cert(sq(Q), sq(G))
        out.append(dict(T=float(T), centre=float(c), bumps=n, positions=x, room_plain=float(r1), cert_plain=c1, room_sq=float(r2), cert_sq=c2, seconds=time.time() - t))
        print(f'T {T:5.0f} member {mi} (centre {c:7.1f}, {n} bumps): plain room {r1:.4f} certified >= {c1} | squared room {r2:.4f} certified >= {c2} ({time.time()-t:.0f}s)', flush=True)
        json.dump(out, open('certs_squared_trios.json', 'w'), indent=1)
ok = sum(o['cert_sq'] is not None for o in out); print(f'squared members certified: {ok}/{len(out)}; plain: {sum(o["cert_plain"] is not None for o in out)}/{len(out)}')
