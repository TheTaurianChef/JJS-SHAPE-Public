"""Go after the crowded zeros (Jason Viera Sr.: "Let's do it."). tolerance.py showed the misses come from zeros whose
neighbours sit closer than the average spacing. Two remedies, tested on the chain's windows 120,000-240,000 and
960,000-1,920,000:
  * a fifth fin, searched with extra weight on crowded heights (nearer neighbour < 0.8 mean spacings, found from Hardy's
    wave). A fin switched on only in clusters would still have to be paid for over the whole window (the mean-value bound
    averages over every height), so the fifth fin is simply part of the block and its full cost is counted;
  * a finer tile for clusters: the product of THREE sums (bumps at x_i + x_j + x_k), squeezed under the same ceiling (same
    prime reach, so no extra close-prime cost), about 25 bumps instead of 17.
Each variant is searched like chain.py (hear a zero 0.2 off as often as possible, crowded heights weighted x3, provable cost
<= 0.9) and then measured on 60 fresh heights per window: the smallest distance heard (delta*), crowded vs isolated.
Usage: python3 cluster.py"""
import json, math, time, numpy as np, scipy.linalg as la, scipy.optimize as so
import diet
from diet import Facet
from hardysteer import zeros_from_Z
from accelgrow import tile0, span0, merge
exec(open('chain.py').read().split("def window(state, T0):")[0].split("from accelgrow import tile0, span0, merge")[1])   # bill_matrix, lmin_b
hist = json.load(open('chain.json')); FINS = np.load('chain_all_fins.npy'); Tidx = {h['T']: i for i, h in enumerate(hist)}
base2 = merge((tile0[:, None] + tile0[None, :]).ravel(), 0.45)
base3 = merge((tile0[:, None, None] + tile0[None, :, None] + tile0[None, None, :]).ravel(), 0.675)
grid = np.arange(0.0125, 0.401, 0.0125)

def heights(T0, rng, per):
    out = []
    for sp in (T0, int(1.5*T0), 2*T0 - 300):
        gz = zeros_from_Z(sp - 45, sp + 345)
        for T in rng.uniform(sp, sp + 300, per):
            i = int(np.argmin(np.abs(gz - T))); L = math.log(T/(2*math.pi)); s = 2*math.pi/L
            out.append((float(T), gz, min(gz[i] - gz[i-1], gz[i+1] - gz[i])/s))
    return out

def run(T0, label, base, k, divisor, W_start=None):
    t0 = time.time(); s_cap = (math.log(T0) - 2)/span0; tile = base*s_cap/divisor; n = len(tile)
    f = Facet(tile); K = f.K; Kr = K + 1e-10*np.eye(n); Lc = la.cholesky(Kr, lower=True); Li = la.inv(Lc)
    G = bill_matrix(f, float(T0)); rng = np.random.default_rng(T0 % 99991)
    R = []
    for sp in (T0, int(1.5*T0), 2*T0 - 300):
        diet.gam_all = zeros_from_Z(sp - 45, sp + 345); R += [f.form(T) - f.P(T) for T in np.linspace(sp, sp + 300, 15)]
    R = np.array(R); Hs, wts = [], []
    for T, gz, g in heights(T0, rng, 25):
        diet.gam_all = gz; Hs.append(f.form(T, 0.2)); wts.append(3.0 if g < 0.8 else 1.0)
    Hs = np.array(Hs); wts = np.array(wts)/np.mean(wts)
    def fins(x): Z = (x[:k*n] + 1j*x[k*n:]).reshape(n, k); Q, _ = np.linalg.qr(Z); return Li.conj().T @ Q
    def to_x(W): Q = Lc.conj().T @ W; return np.concatenate([Q.real.ravel(), Q.imag.ravel()])
    def bill(W):
        U = np.einsum('ai,bj->ijab', W.conj(), W).reshape(k*k, n*n); return float(np.real(np.einsum('ka,ab,kb->', U, G, U.conj())))
    def measure(W): rm = lmin_b(W, R); return bill(W)/rm.min()**2, rm.min()
    def obj(x):
        W = fins(x); cost, room = measure(W)
        if room <= 0: return 50.0
        hd = lmin_b(W, Hs); return np.mean(wts*np.logaddexp(0, (hd + 0.02*room)/(0.01*room)))*0.01 + 30*max(0.0, math.log(cost/0.9))**2
    if W_start is None:                                        # weakest directions of the form, averaged
        vs = [la.eigh(M, Kr)[1][:, 0] for M in Hs[:30]]
        Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K @ v).real for v in vs)/len(vs); w, V = la.eigh(K @ Pr @ K, Kr)
        W0 = V[:, np.argsort(w)[::-1]][:, :k]
    else:
        W0 = W_start
        if W0.shape[1] < k:                                    # add the next weakest direction, K-orthogonal to the rest
            vs = [la.eigh(M, Kr)[1][:, 0] for M in Hs[:30]]
            Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K @ v).real for v in vs)/len(vs); w, V = la.eigh(K @ Pr @ K, Kr)
            V = V[:, np.argsort(w)[::-1]]; extra = []
            for j in range(n):
                v = V[:, j] - W0 @ (W0.conj().T @ K @ V[:, j])
                if np.real(np.conj(v) @ K @ v) > 1e-3: extra.append(v/np.sqrt(np.real(np.conj(v) @ K @ v)))
                if W0.shape[1] + len(extra) == k: break
            W0 = np.column_stack([W0] + extra)
    if W_start is not None and k == W_start.shape[1] and divisor == 2:
        W = W0                                                 # baseline: the chain's own fins, unchanged
    else:
        W = fins(so.minimize(obj, to_x(W0), method='L-BFGS-B', options={'maxiter': 120}).x)
    cost, room = measure(W)
    rng2 = np.random.default_rng(T0 % 99991 + 7); res = []
    for T, gz, g in heights(T0, rng2, 20):
        diet.gam_all = gz; hears = lambda dl: lmin_b(W, f.form(T, dl)[None])[0] < 0
        kk = next((i for i, dl in enumerate(grid) if hears(dl)), None)
        if kk is None: ds = np.inf
        else:
            lo, hi = (grid[kk-1] if kk else 0.0), grid[kk]
            for _ in range(7):
                m = (lo + hi)/2; lo, hi = (lo, m) if hears(m) else (m, hi)
            ds = hi
        res.append((ds, g))
    d = np.array([r[0] for r in res]); g = np.array([r[1] for r in res]); cr = g < 0.8
    rec = dict(T=T0, label=label, bumps=n, fins=k, cost=cost, room=room, median=float(np.median(d)), worst=float(d.max()),
               crowded=float(np.median(d[cr])), isolated=float(np.median(d[~cr])), n_crowded=int(cr.sum()),
               miss_02=float(np.mean(d > 0.2)), miss_015=float(np.mean(d > 0.15)), seconds=round(time.time() - t0))
    print(f"  {label:34s} {n:2d} bumps, {k} fins | provable {cost:.2f} | closest heard: median {rec['median']:.3f}, worst {rec['worst']:.3f}"
          f" | crowded {rec['crowded']:.3f} vs isolated {rec['isolated']:.3f} ({rec['n_crowded']} crowded) | missed at 0.2 / 0.15: "
          f"{rec['miss_02']:.0%} / {rec['miss_015']:.0%} | {rec['seconds']}s", flush=True)
    return rec, W

out = []
for T0 in (120000, 960000):
    print(f"window {T0:,}-{2*T0:,}", flush=True); W4 = FINS[Tidx[T0]]
    r, _ = run(T0, "chain fins (baseline)", base2, 4, 2, W4); out.append(r)
    r, _ = run(T0, "fifth fin, crowded-weighted", base2, 5, 2, W4); out.append(r)
    r, W3 = run(T0, "three-sum tile, 4 fins", base3, 4, 3); out.append(r)
    r, _ = run(T0, "three-sum tile, 5 fins", base3, 5, 3, W3); out.append(r)
    json.dump(out, open('cluster.json', 'w'), indent=1)
