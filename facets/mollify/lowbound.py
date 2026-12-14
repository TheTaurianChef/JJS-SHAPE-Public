"""Low-bound fins (Jason Viera Sr.: "something that does what the four fins do, but better"). The four fins of the heat
sink were the four weakest directions of the best tile. Here four FIXED fins are searched for directly against the
provable bill: Montgomery-Vaughan cost (entry by entry, window H = 300, as in heatsink.py: 11.75 for the old fins)
divided by room^2, while keeping the hearing (a zero 0.2 off the line heard at the test heights). A smooth penalty
pushes lambda_min of the planted form below zero at every test height; its weight is swept to trace the trade-off.
Usage: python3 lowbound.py"""
import json, math, numpy as np, scipy.linalg as la, scipy.optimize as so
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); H = 300.0; Ts = np.linspace(1100, 1400, 120); Tf = np.linspace(1100, 1400, 1500)
M0 = [f.form(T) for T in Ts]; Ps = [f.P(T) for T in Ts]; R = np.array([M - P for M, P in zip(M0, Ps)])
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); V = V[:, np.argsort(w)[::-1]]
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]
C = np.concatenate([-WT*(An + np.conj(np.swapaxes(Bn, 1, 2)))/2, -WT*(Bn + np.conj(np.swapaxes(An, 1, 2)))/2])
fr = np.concatenate([f.LN, -f.LN]); s_ = np.sort(fr); d = np.full(len(s_), np.inf); g = np.diff(s_)
d[1:] = np.minimum(d[1:], g); d[:-1] = np.minimum(d[:-1], g); wmv = np.empty(len(fr)); wmv[np.argsort(fr)] = 1 + 3*math.pi/(H*d)
Th = Ts[::4]; Hd = {dd: np.array([f.form(T, dd) for T in Th]) for dd in (0.05, 0.1, 0.2)}
Lc = la.cholesky(f.K, lower=True); Li = la.inv(Lc)
def fins(x, k=4):                      # parameters -> K-orthonormal 8 x k block
    Z = (x[:8*k] + 1j*x[8*k:]).reshape(8, k); Q, _ = np.linalg.qr(Z); return Li.conj().T @ Q
def parts(W):
    c = np.einsum('ki,nkl,lj->nij', W.conj(), C, W)
    bill = np.sum(np.sum(np.abs(c)**2, axis=(1, 2))*wmv)
    rm = np.linalg.eigvalsh(np.einsum('ki,tkl,lj->tij', W.conj(), R, W))[:, 0]
    hd = np.linalg.eigvalsh(np.einsum('ki,tkl,lj->tij', W.conj(), Hd[0.2], W))[:, 0]
    return bill, rm, hd
def objective(x, lam, k=4):
    bill, rm, hd = parts(fins(x, k)); room = -np.log(np.sum(np.exp(-rm/0.05)))*0.05          # soft minimum
    if room <= 0: return 50.0
    return math.log(bill/room**2) + lam*np.mean(np.logaddexp(0, (hd + 0.02*room)/(0.01*room)))*0.01
def report(W, label):
    bill, rm, _ = parts(W); room = rm.min(); cost = bill/room**2
    E = np.exp(1j*np.outer(Tf, fr)); X = np.einsum('tn,nij->tij', E, np.einsum('ki,nkl,lj->nij', W.conj(), C, W))
    X = (X + np.conj(np.swapaxes(X, 1, 2)))/2; true = np.mean(np.max(np.linalg.eigvalsh(X)**2, 1))/room**2
    hear = "/".join(f"{np.mean(np.linalg.eigvalsh(np.einsum('ki,tkl,lj->tij', W.conj(), Hd[dd], W))[:, 0] < 0):.0%}" for dd in Hd)
    print(f"  {label}: provable cost {cost:.2f} | true cost {true:.3f} | room {room:.3g} | hears d=0.05/0.1/0.2: {hear}", flush=True)
    return dict(provable=cost, true=true, room=room, hears=hear)
def to_x(W):
    Q = Lc.conj().T @ W; return np.concatenate([Q.real.ravel(), Q.imag.ravel()])
print("best tile, window 1100-1400, four fixed fins")
out = {'old': report(V[:, :4], 'old fins (four weakest directions)')}
rng = np.random.default_rng(1); best = {}
for lam in (0, 3, 30):
    runs = []
    for start in range(2):
        x0 = to_x(V[:, :4]) + (0 if start == 0 else 0.3*rng.standard_normal(64))
        r = so.minimize(objective, x0, args=(lam,), method='L-BFGS-B', options={'maxiter': 150})
        runs.append((r.fun, r.x))
    xb = min(runs, key=lambda t: t[0])[1]; best[lam] = xb
    out[f'lam{lam}'] = report(fins(xb), f"low-bound fins, hearing weight {lam:>2}")
json.dump({k: v for k, v in out.items()}, open('lowbound.json', 'w'), indent=1)
np.save('lowbound_fins.npy', np.array([fins(best[l]) for l in best]))
