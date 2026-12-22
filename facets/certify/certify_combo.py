import sys, os, json, time, math, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '..')
import certify as C
from flint import arb, arb_mat
old = json.load(open('certs_squared_trios.json')); w = 1.0
subsets = [s for r in range(5) for s in itertools.combinations([2, 3, 5, 7], r)]
def peel_part(xs, T, p):
    X = sorted(xs); n = len(X); lp = arb(p).log(); P = arb_mat(n, n); W = arb(w); TT = arb(T)
    top = X[-1] - X[0] + 2*w; kmax = int(top/math.log(p)) + 2
    for i in range(n):
        for j in range(n):
            s = abs(arb(X[i]) - arb(X[j])); acc = arb(0)
            for k in range(1, kmax + 1):
                q = arb(p)**k; lq = k*lp; wt = lp/q.sqrt()
                acc += wt*C.K_arb(lq - s, W, TT)
                if float(s.mid()) < 2*w - 1e-12: acc += wt*C.K_arb(lq + s, W, TT)
            P[i, j] = acc
    return P
def flipsq(M):
    n = M.nrows(); R = arb_mat(n, n)
    for i in range(n):
        for j in range(n): R[i, j] = M[i, j]*M[n-1-i, n-1-j]
    return R
def fl(M): return np.array([[float(M[i, j].mid()) for j in range(M.ncols())] for i in range(M.nrows())])
def best_cert(Q, G):
    r = C.float_room(Q, G)
    for f in (0.98, 0.9, 0.75, 0.5):
        rr = float(f'{f*r:.3g}')
        if rr > 0 and C.certify(Q, G, arb(rr)): return float(r), rr
    return float(r), None
import scipy.linalg as la
out = []
for o in old:
    t = time.time(); x = o['positions']; c = o['centre']
    Q, G = C.build(x, arb(w), arb(c)); parts = {p: peel_part(x, c, p) for p in (2, 3, 5, 7)}
    Gf = fl(flipsq(G)); score = {}
    for s in subsets:
        Qs = Q
        for p in s: Qs = Qs + parts[p]
        score[s] = la.eigh(fl(flipsq(Qs)), Gf, eigvals_only=True)[0]
    best = max(subsets, key=lambda s: score[s]); Qp = Q
    for p in best: Qp = Qp + parts[p]
    r1, c1 = best_cert(Qp, G); r2, c2 = best_cert(flipsq(Qp), flipsq(G))
    rec = dict(T=o['T'], centre=c, peel=list(best), room_peeled=r1, cert_peeled=c1, room_combo=r2, cert_combo=c2,
               old_cert_plain=o['cert_plain'], old_cert_sq=o['cert_sq'], seconds=time.time() - t)
    out.append(rec); json.dump(out, open('certs_combo.json', 'w'), indent=1)
    print(f"centre {c:7.1f} peel {str(list(best)):12s}: peeled plain >= {c1} (was {o['cert_plain']}) | flipped square >= {c2} (squared was {o['cert_sq']}) ({time.time()-t:.0f}s)", flush=True)
ok = sum(r['cert_combo'] is not None for r in out)
print(f"certified: {ok}/{len(out)} combo; {sum(r['cert_peeled'] is not None for r in out)}/{len(out)} peeled plain")
