"""Tile of tiles (Jason Viera Sr.: "create a tile of tiles whose fins are independently represented, capture each value and
compare the misses"). Six sub-tiles: the six best shapes of the tile library (nine_state history: 15, 14, 17, 11, 0, 10).
Each is grown by the product of its sums and squeezed under the ceiling (prime reach = the window's starting height), gets
its OWN four fins (searched as in chain.py: hear a zero 0.2 off as often as possible, provable cost <= 0.9) and its own
bound. On the same 60 fresh heights per window every sub-tile's value is captured: delta* = the smallest distance off the
line it hears. Then the misses are compared: do the sub-tiles miss the same zeros (rank correlation of delta*, overlap of
misses), and what does the tile of tiles hear when ANY sub-tile hears (delta* = min over sub-tiles)?
Bound for the tile of tiles: each sub-tile's mean bound controls its own failing share; certifying with whichever sub-tile
hears costs at most the SUM of the sub-tile bounds (conservative). Usage: python3 tiles.py"""
import json, math, time, numpy as np, scipy.linalg as la, scipy.optimize as so
import diet
from diet import Facet
from hardysteer import zeros_from_Z
from accelgrow import merge
exec(open('chain.py').read().split("def window(state, T0):")[0].split("from accelgrow import tile0, span0, merge")[1])   # bill_matrix, lmin_b
st = json.load(open('nine_state.json')); IDS = [15, 14, 17, 11, 0, 10]
grid = np.arange(0.0125, 0.401, 0.0125)

def heights(T0, seed, per):
    rng = np.random.default_rng(seed); out = []
    for sp in (T0, int(1.5*T0), 2*T0 - 300):
        gz = zeros_from_Z(sp - 45, sp + 345)
        for T in rng.uniform(sp, sp + 300, per):
            i = int(np.argmin(np.abs(gz - T))); s = 2*math.pi/math.log(T/(2*math.pi))
            out.append((float(T), gz, min(gz[i] - gz[i-1], gz[i+1] - gz[i])/s))
    return out

def subtile(T0, tid, search, test, R_spots):
    t = np.asarray(st['tiles'][tid]); span = t.max() - t.min()
    base = merge((t[:, None] + t[None, :]).ravel(), 0.45*span/7.35)
    tile = base*(math.log(T0) - 2)/(2*span); n = len(tile)
    f = Facet(tile); K = f.K; Kr = K + 1e-10*np.eye(n); Lc = la.cholesky(Kr, lower=True); Li = la.inv(Lc); G = bill_matrix(f, float(T0))
    R = []
    for sp, gz in R_spots:
        diet.gam_all = gz; R += [f.form(T) - f.P(T) for T in np.linspace(sp, sp + 300, 15)]
    R = np.array(R); Hs = []
    for T, gz, g in search:
        diet.gam_all = gz; Hs.append(f.form(T, 0.2))
    Hs = np.array(Hs)
    def fins(x): Z = (x[:4*n] + 1j*x[4*n:]).reshape(n, 4); Q, _ = np.linalg.qr(Z); return Li.conj().T @ Q
    def to_x(W): Q = Lc.conj().T @ W; return np.concatenate([Q.real.ravel(), Q.imag.ravel()])
    def bill(W): U = np.einsum('ai,bj->ijab', W.conj(), W).reshape(16, n*n); return float(np.real(np.einsum('ka,ab,kb->', U, G, U.conj())))
    def measure(W): rm = lmin_b(W, R); return bill(W)/rm.min()**2, rm.min()
    def obj(x):
        W = fins(x); cost, room = measure(W)
        if room <= 0: return 50.0
        hd = lmin_b(W, Hs); return np.mean(np.logaddexp(0, (hd + 0.02*room)/(0.01*room)))*0.01 + 30*max(0.0, math.log(cost/0.9))**2
    vs = [la.eigh(M, Kr)[1][:, 0] for M in Hs[:30]]
    Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K @ v).real for v in vs)/len(vs); w, V = la.eigh(K @ Pr @ K, Kr)
    W = fins(so.minimize(obj, to_x(V[:, np.argsort(w)[::-1]][:, :4]), method='L-BFGS-B', options={'maxiter': 120}).x)
    cost, room = measure(W); d = []
    for T, gz, g in test:
        diet.gam_all = gz; hears = lambda dl: lmin_b(W, f.form(T, dl)[None])[0] < 0
        kk = next((i for i, dl in enumerate(grid) if hears(dl)), None)
        if kk is None: d.append(np.inf); continue
        lo, hi = (grid[kk-1] if kk else 0.0), grid[kk]
        for _ in range(7):
            m = (lo + hi)/2; lo, hi = (lo, m) if hears(m) else (m, hi)
        d.append(hi)
    return dict(tile=tid, bumps=n, cost=cost, room=room), np.array(d)

out = {}
for T0 in (120000, 960000):
    t0 = time.time(); print(f"window {T0:,}-{2*T0:,}", flush=True)
    search = heights(T0, T0 % 99991, 25); test = heights(T0, T0 % 99991 + 7, 20)
    R_spots = [(sp, zeros_from_Z(sp - 45, sp + 345)) for sp in (T0, int(1.5*T0), 2*T0 - 300)]
    g = np.array([x[2] for x in test]); cr = g < 0.8; D = []; recs = []
    for tid in IDS:
        rec, d = subtile(T0, tid, search, test, R_spots); D.append(d); recs.append(rec)
        print(f"  sub-tile {tid:2d} ({rec['bumps']} bumps): provable {rec['cost']:.2f} | closest heard median {np.median(d):.3f} "
              f"(crowded {np.median(d[cr]):.3f}, isolated {np.median(d[~cr]):.3f}) | missed at 0.15: {np.mean(d > 0.15):.0%}", flush=True)
    D = np.array(D); U = D.min(0); best = np.argmin(D, 0)
    rk = lambda a: np.argsort(np.argsort(a)).astype(float)
    C = np.array([[np.corrcoef(rk(D[i]), rk(D[j]))[0, 1] for j in range(len(IDS))] for i in range(len(IDS))])
    off = C[~np.eye(len(IDS), dtype=bool)]
    M = D > 0.15; both = [(M[i] & M[j]).sum()/max(1, min(M[i].sum(), M[j].sum())) for i in range(len(IDS)) for j in range(i+1, len(IDS))]
    cost_sum = sum(r['cost'] for r in recs)
    print(f"  tile of tiles (any sub-tile hears): closest heard median {np.median(U):.3f}, worst {U.max():.3f} "
          f"(crowded {np.median(U[cr]):.3f}, isolated {np.median(U[~cr]):.3f}) | missed at 0.15: {np.mean(U > 0.15):.0%}, at 0.12: {np.mean(U > 0.12):.0%}")
    print(f"  do they miss the same zeros? rank correlation of delta* between sub-tiles: median {np.median(off):.2f} (range {off.min():.2f} to {off.max():.2f});"
          f" of two sub-tiles' misses at 0.15, the share they have in common: median {np.median(both):.0%}")
    print(f"  which sub-tile hears closest, how often: " + ", ".join(f"{IDS[i]}: {np.mean(best == i):.0%}" for i in range(len(IDS))))
    print(f"  bound for the tile of tiles (sum of sub-tile bounds, conservative): {cost_sum:.2f} | {round(time.time() - t0)}s", flush=True)
    out[T0] = dict(subtiles=recs, delta=D.tolist(), gaps=g.tolist(), union=U.tolist(), corr=C.tolist(), cost_sum=cost_sum)
    json.dump(out, open('tiles.json', 'w'), indent=1)
