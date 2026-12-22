import sys, os, json, time, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '..')
import certify as C, design as D
from flint import arb, arb_mat
P1 = json.load(open('certificates_17_1902.json'))
def sq(M):
    n = M.nrows(); R = arb_mat(n, n)
    for i in range(n):
        for j in range(n): R[i, j] = M[i, j]*M[i, j]
    return R
def best(Q, G):
    r = C.float_room(Q, G)
    for f in (0.98, 0.9, 0.75, 0.5):
        rr = float(f'{f*r:.3g}')
        if rr > 0 and C.certify(Q, G, arb(rr)): return float(r), rr
    return float(r), None
par, fn = int(sys.argv[1]), sys.argv[2]; w = 1.0
out = json.load(open(fn)) if os.path.exists(fn) else []
done = {o['i'] for o in out if o['member'] == 2}; out = [o for o in out if o['i'] in done]
for i in range(par, 300, 2):
    if i in done: continue
    T = P1[i]['T']
    for m, c in enumerate((T - 0.5, T, T + 0.5)):
        if m == 1: x = P1[i]['positions']
        else:
            n = int(round(D.count_in_window(c, w))) + 1
            x = [float(v) for v in D.designed_positions(n, w, np.random.default_rng(5000 + 3*i + m))] if n > 1 else [0.0]
        t = time.time(); Q, G = C.build(x, arb(w), arb(c))
        r1, c1 = best(Q, G); r2, c2 = best(sq(Q), sq(G))
        out.append(dict(i=i, member=m, centre=c, window=[c - math.pi, c + math.pi], bumps=len(x), positions=x,
                        room_plain=r1, cert_plain=c1, room_sq=r2, cert_sq=c2, seconds=time.time() - t))
        print(f'i {i:3d} m {m} centre {c:8.2f} bumps {len(x)} plain>={c1} squared>={c2} ({time.time()-t:.0f}s)', flush=True)
    json.dump(out, open(fn, 'w'), indent=1)
