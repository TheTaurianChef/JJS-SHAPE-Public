"""Low-bound fins, searched against many heights (Jason Viera Sr.). lowbound.py found four fixed fins with provable cost
4.23 (old fins 11.75) hearing a zero 0.2 off the line at its 30 search heights, but less on new heights. Here the hearing
penalty uses 200 heights spread over five windows (40 each in 1100-1400, 1500-1800, 2000-2300, 2500-2800, 3100-3400),
and the room is the minimum over all five windows. Fixed fins + the Montgomery-Vaughan bill do not depend on where the
window of length 300 sits, so the provable cost holds for every window where the room holds.
Test: fresh random heights (new seed) in the same five windows and in an unseen window 3600-3900.
Usage: python3 lowbound2.py [H]  (window length, default 300)"""
import json, math, numpy as np, scipy.linalg as la, scipy.optimize as so
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
import sys; f = Facet(tile); H = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
wins = [(1100, 1400), (1500, 1800), (2000, 2300), (2500, 2800), (3100, 3400)]
rng = np.random.default_rng(11)
Tr = np.concatenate([np.linspace(a, b, 40) for a, b in wins])                       # room heights
R = np.array([f.form(T) - f.P(T) for T in Tr])
Th = np.concatenate([rng.uniform(a, b, 40) for a, b in wins])                       # hearing (search) heights
Hd = np.array([f.form(T, 0.2) for T in Th])
M0 = [f.form(T) for T in np.linspace(1100, 1400, 120)]
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); V = V[:, np.argsort(w)[::-1]]
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]
C = np.concatenate([-WT*(An + np.conj(np.swapaxes(Bn, 1, 2)))/2, -WT*(Bn + np.conj(np.swapaxes(An, 1, 2)))/2])
fr = np.concatenate([f.LN, -f.LN]); s_ = np.sort(fr); d = np.full(len(s_), np.inf); g = np.diff(s_)
d[1:] = np.minimum(d[1:], g); d[:-1] = np.minimum(d[:-1], g); wmv = np.empty(len(fr)); wmv[np.argsort(fr)] = 1 + 3*math.pi/(H*d)
Lc = la.cholesky(f.K, lower=True); Li = la.inv(Lc)
def fins(x):
    Z = (x[:32] + 1j*x[32:]).reshape(8, 4); Q, _ = np.linalg.qr(Z); return Li.conj().T @ Q
def to_x(W):
    Q = Lc.conj().T @ W; return np.concatenate([Q.real.ravel(), Q.imag.ravel()])
lam_min = lambda W, M: np.linalg.eigvalsh(np.einsum('ki,tkl,lj->tij', W.conj(), M, W))[:, 0]
def parts(W):
    c = np.einsum('ki,nkl,lj->nij', W.conj(), C, W); bill = np.sum(np.sum(np.abs(c)**2, axis=(1, 2))*wmv)
    return bill, lam_min(W, R), lam_min(W, Hd)
def objective(x, lam):
    bill, rm, hd = parts(fins(x)); room = -np.log(np.sum(np.exp(-rm/0.05)))*0.05
    if room <= 0: return 50.0
    return math.log(bill/room**2) + lam*np.mean(np.logaddexp(0, (hd + 0.02*room)/(0.01*room)))*0.01
test = {f'{a}-{b}': np.random.default_rng(99).uniform(a, b, 40) for a, b in wins + [(3600, 3900)]}
Ht = {k: {dd: np.array([f.form(T, dd) for T in v]) for dd in (0.1, 0.2, 0.3)} for k, v in test.items()}
def report(W, label):
    bill, rm, hd = parts(W); room = rm.min(); cost = bill/room**2
    Tf = np.linspace(1100, 1400, 1500); E = np.exp(1j*np.outer(Tf, fr)); X = np.einsum('tn,nij->tij', E, np.einsum('ki,nkl,lj->nij', W.conj(), C, W))
    X = (X + np.conj(np.swapaxes(X, 1, 2)))/2; true = np.mean(np.max(np.linalg.eigvalsh(X)**2, 1))/room**2
    srch = np.mean(hd < 0)
    fresh = {k: [float(np.mean(lam_min(W, Ht[k][dd]) < 0)) for dd in (0.1, 0.2, 0.3)] for k in Ht}
    print(f"  {label}: provable {cost:.2f} | true (1100-1400) {true:.3f} | room {room:.3g} | hears 0.2 at search heights {srch:.0%}", flush=True)
    print("     fresh heights, hears 0.1/0.2/0.3: " + "; ".join(f"{k}: " + "/".join(f"{x:.0%}" for x in v) for k, v in fresh.items()), flush=True)
    return dict(provable=cost, true=true, room=room, search=srch, fresh=fresh)
print("best tile, four fixed fins, hearing searched over 200 heights in five windows")
out = {'old': report(V[:, :4], 'old fins')}
W1 = np.load('lowbound_fins.npy')[2]; out['first'] = report(W1, 'first low-bound fins (30 heights)')
best = {}
for lam in (10, 30, 100):
    runs = []
    for x0 in (to_x(W1), to_x(V[:, :4])):
        r = so.minimize(objective, x0, args=(lam,), method='L-BFGS-B', options={'maxiter': 150}); runs.append((r.fun, r.x))
    best[lam] = min(runs, key=lambda t: t[0])[1]
    out[f'lam{lam}'] = report(fins(best[lam]), f"new fins, hearing weight {lam}")
json.dump(out, open(f'lowbound2_H{int(H)}.json', 'w'), indent=1); np.save(f'lowbound2_fins_H{int(H)}.npy', np.array([fins(best[l]) for l in best]))
