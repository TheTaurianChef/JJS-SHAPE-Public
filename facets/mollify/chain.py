"""Chained windows (Jason Viera Sr.: "pass the created information to the next function as a variable by reference so that
every window gets the data as it changes").
Windows follow each other with no gap: [30,000, 60,000], [60,000, 120,000], ... (each as long as its starting height). One
mutable state object is passed by reference from window to window: the base tile (product of its sums, merged once so the
bump set stays the same), the current fins, and the history. Each window:
  1. scales the tile to its ceiling (prime reach e^(span+2) = its starting height),
  2. starts from the fins left in the state by the previous window and re-searches them: hear a zero 0.2 off the line as
     often as possible while the provable cost (Montgomery-Vaughan, window length = starting height) stays <= 0.9,
  3. checks room and hearing on fresh heights at the bottom, middle and top of the window,
  4. writes the new fins, numbers and what changed back into the state.
Usage: python3 chain.py"""
import json, math, time, numpy as np, scipy.linalg as la, scipy.optimize as so
import diet
from diet import Facet
from hardysteer import zeros_from_Z
from accelgrow import tile0, span0, merge

lmin_b = lambda W, M: np.linalg.eigvalsh(np.einsum('ki,tkl,lj->tij', W.conj(), M, W))[:, 0]

def bill_matrix(f, H):
    """G = sum_f w_f vec(C_f) vec(C_f)^H, so that bill(W) = sum_ij u_ij^T G conj(u_ij), u_ij = conj(W_:i) (x) W_:j."""
    n = len(f.x); fr = np.concatenate([f.LN, -f.LN]); o = np.argsort(fr); d = np.full(len(fr), np.inf); g = np.diff(fr[o])
    d[1:] = np.minimum(d[1:], g); d[:-1] = np.minimum(d[:-1], g); dd = np.empty(len(fr)); dd[o] = d
    wmv = 1 + 3*math.pi/(H*dd); G = np.zeros((n*n, n*n), complex); N = len(f.LN)
    for c0 in range(0, N, 4000):
        e = min(c0 + 4000, N)
        a = np.moveaxis(f.A[:, :, c0:e], 2, 0); b = np.moveaxis(f.B[:, :, c0:e], 2, 0); wt = f.WT[c0:e, None, None]
        for C, wm in ((-wt*(a + np.conj(np.swapaxes(b, 1, 2)))/2, wmv[c0:e]), (-wt*(b + np.conj(np.swapaxes(a, 1, 2)))/2, wmv[N+c0:N+e])):
            V = C.reshape(len(C), -1); G += (V.T*wm) @ V.conj()
    return G

def window(state, T0):
    """One window [T0, 2*T0]; reads and updates `state` in place."""
    t0 = time.time(); s_cap = (math.log(T0) - 2)/span0; tile = state['base']*s_cap/2; n = len(tile)
    f = Facet(tile); K = f.K; Lc = la.cholesky(K, lower=True); Li = la.inv(Lc)
    G = bill_matrix(f, float(T0)); rng = np.random.default_rng(int(T0) % 1000003)
    spots = [T0, int(1.5*T0), 2*T0 - 300]; R, Hs, Ht = [], [], {}
    for sp in spots:                                         # zeros, room heights, search heights, fresh test heights
        diet.gam_all = zeros_from_Z(sp - 45, sp + 345)
        R += [f.form(T) - f.P(T) for T in np.linspace(sp, sp + 300, 15)]
        Hs += [f.form(T, 0.2) for T in rng.uniform(sp, sp + 300, 20)]
        Tt = rng.uniform(sp, sp + 300, 20); Ht[sp] = {dl: np.array([f.form(T, dl) for T in Tt]) for dl in (0.1, 0.2, 0.3)}
    R = np.array(R); Hs = np.array(Hs)
    def fins(x): Z = (x[:4*n] + 1j*x[4*n:]).reshape(n, 4); Q, _ = np.linalg.qr(Z); return Li.conj().T @ Q
    def to_x(W): Q = Lc.conj().T @ W; return np.concatenate([Q.real.ravel(), Q.imag.ravel()])
    def bill(W): U = np.einsum('ai,bj->ijab', W.conj(), W).reshape(16, n*n); return float(np.real(np.einsum('ka,ab,kb->', U, G, U.conj())))
    def measure(W):
        rm = lmin_b(W, R); room = rm.min(); return bill(W)/room**2, room, rm
    def obj(x):
        W = fins(x); cost, room, rm = measure(W)
        if room <= 0: return 50.0
        hd = lmin_b(W, Hs); hear = np.mean(np.logaddexp(0, (hd + 0.02*room)/(0.01*room)))*0.01
        return hear + 30*max(0.0, math.log(cost/0.9))**2
    if state['fins'] is None:                                # first window: four weakest directions
        vs = [la.eigh(M, K + 1e-10*np.eye(n))[1][:, 0] for M in Hs[:20]]
        Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K @ v).real for v in vs)/len(vs); w, V = la.eigh(K @ Pr @ K, K + 1e-10*np.eye(n))
        W0 = V[:, np.argsort(w)[::-1]][:, :4]
    else:
        W0 = state['fins']                                   # handed on by the previous window
    c_in, room_in, _ = measure(W0); h_in = np.mean(lmin_b(W0, Hs) < 0)
    r = so.minimize(obj, to_x(W0), method='L-BFGS-B', options={'maxiter': 120}); W = fins(r.x)
    cost, room, rm = measure(W)
    hear = {sp: {dl: float(np.mean(lmin_b(W, Ht[sp][dl]) < 0)) for dl in Ht[sp]} for sp in spots}
    rec = dict(T=T0, window=[T0, 2*T0], bumps=n, primes=int(len(f.LN)), room=float(room),
               room_bottom_mid_top=[float(rm[i*15:(i+1)*15].min()) for i in range(3)],
               inherited=dict(cost=float(c_in), hears02_search=float(h_in)), cost=float(cost),
               hears={str(k): v for k, v in hear.items()}, seconds=round(time.time() - t0))
    state['fins'] = W; state['history'].append(rec); state.setdefault('all_fins', []).append(W)          # the state changes in place: the next window sees this
    return rec

state = {'base': merge((tile0[:, None] + tile0[None, :]).ravel(), 0.45), 'fins': None, 'history': []}
print(f"one state passed through every window; base tile {len(state['base'])} bumps (product of sums)", flush=True)
T0 = 30000
while T0 < 3_000_000:
    rec = window(state, T0)
    h = rec['hears']; fmt = lambda dl: "/".join(f"{h[k][dl]:.0%}" for k in h)
    print(f"window {rec['window'][0]:,}-{rec['window'][1]:,}: {rec['primes']} prime powers | handed in: cost {rec['inherited']['cost']:.2f}, "
          f"hears 0.2 {rec['inherited']['hears02_search']:.0%} | after: provable {rec['cost']:.2f}, room {rec['room']:.2f} "
          f"(bottom/mid/top {'/'.join(f'{x:.2f}' for x in rec['room_bottom_mid_top'])}) | fresh, bottom/mid/top: hears 0.2 {fmt(0.2)}, "
          f"0.3 {fmt(0.3)}, 0.1 {fmt(0.1)} | {rec['seconds']}s", flush=True)
    json.dump(state['history'], open('chain.json', 'w'), indent=1); np.save('chain_fins.npy', state['fins']); np.save('chain_all_fins.npy', np.array(state['all_fins']))
    T0 *= 2
