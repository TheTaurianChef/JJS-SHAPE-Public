"""Mapped chain (Jason Viera Sr.: "map it and hand the map off to the next routine so it knows what to look for. Then as each
new chain is built it maps its own area and passes it on. That will give it the reach value so that it knows the base of
its beginning reach.")
Windows back to back from 30,000, each as long as its starting height. One state is passed by reference: the base tile
(product of its sums), the current fins, and the MAP drawn by the previous window:
  reach      the reach factor F it settled on (prime reach = F x its starting height)
  curve      provable cost at each reach it tried, scaled to the next window's height (the room grows like log(T/2pi), the
             prime bill roughly like log T, so cost moves by the factor log(T_prev/2pi)/log(T/2pi))
  look_for   the gap to the nearest neighbouring zero (in mean spacings) below which its misses piled up: the next window
             weights search heights with a smaller gap x3
  hearing    closest distance heard: median, worst, crowded, isolated
Each window: (1) reads the map, predicts the largest reach whose cost stays <= 0.85 (its starting reach), (2) tests that
reach and the next one up (or down if over), searching the fins from the inherited ones (cost <= 0.9), keeps the largest
reach that fits, (3) maps its own area on 60 fresh heights, (4) writes fins and map back. Reach is capped at 4 million
(memory). Usage: python3 mapchain.py [reach_cap] [top]   e.g. python3 mapchain.py 1.5e7 8e6 on a 32 GB machine"""
import json, math, time, numpy as np, scipy.linalg as la, scipy.optimize as so
import diet
from diet import Facet
from hardysteer import zeros_from_Z
from accelgrow import tile0, span0, merge
exec(open('chain.py').read().split("def window(state, T0):")[0].split("from accelgrow import tile0, span0, merge")[1])   # bill_matrix, lmin_b
import sys
CAP = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0e6     # reach cap: ~4e6 for 7 GB of memory, ~1.5e7 for 32 GB
TOP = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0e6     # last window starts below this height
GRID = np.arange(0.0125, 0.401, 0.0125)

def heights(T0, seed, per):
    rng = np.random.default_rng(seed); out = []
    for sp in (T0, int(1.5*T0), 2*T0 - 300):
        gz = zeros_from_Z(sp - 45, sp + 345)
        for T in rng.uniform(sp, sp + 300, per):
            i = int(np.argmin(np.abs(gz - T))); s = 2*math.pi/math.log(T/(2*math.pi))
            out.append((float(T), gz, min(gz[i] - gz[i-1], gz[i+1] - gz[i])/s))
    return out

def build(state, T0, F, look_for, W_start, search, R_spots):
    tile = state['base']*(math.log(F*T0) - 2)/span0/2; n = len(tile)
    f = Facet(tile); K = f.K; Kr = K + 1e-10*np.eye(n); Lc = la.cholesky(Kr, lower=True); Li = la.inv(Lc); G = bill_matrix(f, float(T0))
    R = []
    for sp, gz in R_spots:
        diet.gam_all = gz; R += [f.form(T) - f.P(T) for T in np.linspace(sp, sp + 300, 15)]
    R = np.array(R); Hs, w = [], []
    for T, gz, g in search:
        diet.gam_all = gz; Hs.append(f.form(T, 0.2)); w.append(3.0 if g < look_for else 1.0)
    Hs = np.array(Hs); w = np.array(w)/np.mean(w)
    def fins(x): Z = (x[:4*n] + 1j*x[4*n:]).reshape(n, 4); Q, _ = np.linalg.qr(Z); return Li.conj().T @ Q
    def to_x(W): Q = Lc.conj().T @ W; return np.concatenate([Q.real.ravel(), Q.imag.ravel()])
    def bill(W): U = np.einsum('ai,bj->ijab', W.conj(), W).reshape(16, n*n); return float(np.real(np.einsum('ka,ab,kb->', U, G, U.conj())))
    def measure(W): rm = lmin_b(W, R); return bill(W)/rm.min()**2, rm.min()
    def obj(x):
        W = fins(x); cost, room = measure(W)
        if room <= 0: return 50.0
        hd = lmin_b(W, Hs); return np.mean(w*np.logaddexp(0, (hd + 0.02*room)/(0.01*room)))*0.01 + 30*max(0.0, math.log(cost/0.9))**2
    if W_start is None:
        vs = [la.eigh(M, Kr)[1][:, 0] for M in Hs[:30]]
        Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K @ v).real for v in vs)/len(vs); ev, V = la.eigh(K @ Pr @ K, Kr)
        W_start = V[:, np.argsort(ev)[::-1]][:, :4]
    W = fins(so.minimize(obj, to_x(W_start), method='L-BFGS-B', options={'maxiter': 120}).x)
    cost, room = measure(W)
    return f, W, cost, room

def map_area(f, W, test):
    d, g = [], []
    for T, gz, gap in test:
        diet.gam_all = gz; hears = lambda dl: lmin_b(W, f.form(T, dl)[None])[0] < 0
        k = next((i for i, dl in enumerate(GRID) if hears(dl)), None)
        if k is None: ds = np.inf
        else:
            lo, hi = (GRID[k-1] if k else 0.0), GRID[k]
            for _ in range(7):
                m = (lo + hi)/2; lo, hi = (lo, m) if hears(m) else (m, hi)
            ds = hi
        d.append(ds); g.append(gap)
    d = np.array(d); g = np.array(g); cr = g < 0.8
    miss = d > np.quantile(d, 0.75)                          # the worst quarter of this area
    look_for = float(np.quantile(g[miss], 0.75)) if miss.any() else 0.8
    return dict(median=float(np.median(d)), worst=float(d.max()), crowded=float(np.median(d[cr])), isolated=float(np.median(d[~cr])),
                miss15=float(np.mean(d > 0.15)), look_for=look_for)

def window(state, T0):
    t0 = time.time(); mp = state['map']; L = math.log(T0/(2*math.pi)); Fmax = CAP/T0
    cands = [F for F in (1, 2, 4, 8, 16, 32) if F <= Fmax + 1e-9]
    if mp is None:
        F0, look_for, pred = 1, 0.8, None
    else:                                                    # read the map: scale its cost curve to this height
        sc = mp['L']/L; pts = sorted((F, c*sc) for F, c in mp['curve'].items())
        Fs = np.array([p[0] for p in pts], float); Cs = np.array([p[1] for p in pts])
        b = np.polyfit(Fs, Cs, 1) if len(Fs) > 1 else np.array([0.02, Cs[0]])
        pred = {F: float(np.polyval(b, F)) for F in cands}
        ok = [F for F in cands if pred[F] <= 0.85]; F0 = max(ok) if ok else 1; look_for = mp['look_for']
    search = heights(T0, T0 % 99991, 25); test = heights(T0, T0 % 99991 + 7, 20)
    R_spots = [(sp, zeros_from_Z(sp - 45, sp + 345)) for sp in (T0, int(1.5*T0), 2*T0 - 300)]
    tried = {}; best = None
    order = [F0] + [F for F in cands if F > F0][:1]
    for F in order:
        f, W, cost, room = build(state, T0, F, look_for, state['fins'], search, R_spots); tried[F] = cost
        if cost <= 0.9 + 1e-6 and (best is None or F > best[0]): best = (F, f, W, cost, room)
    while best is None:                                      # predicted reach too far: step down
        F = max(x for x in cands if x < min(tried)) if any(x < min(tried) for x in cands) else 1
        f, W, cost, room = build(state, T0, F, look_for, state['fins'], search, R_spots); tried[F] = cost
        if cost <= 0.9 + 1e-6 or F == 1: best = (F, f, W, cost, room)
    F, f, W, cost, room = best
    hearing = map_area(f, W, test)
    new_map = dict(T=T0, L=L, reach=F, curve={int(k): float(v) for k, v in tried.items()}, look_for=hearing['look_for'], hearing=hearing)
    rec = dict(T=T0, window=[T0, 2*T0], map_in=None if mp is None else dict(reach=mp['reach'], look_for=mp['look_for']),
               predicted_start=F0, predicted_costs=pred, tried={int(k): float(v) for k, v in tried.items()}, reach=F, cost=float(cost),
               room=float(room), hearing=hearing, seconds=round(time.time() - t0))
    state['fins'] = W; state['map'] = new_map; state['history'].append(rec)   # passed on by reference
    return rec

state = {'base': merge((tile0[:, None] + tile0[None, :]).ravel(), 0.45), 'fins': None, 'map': None, 'history': []}
print(f"mapped chain: one state (tile, fins, map) passed window to window; reach capped at {CAP:,.0f} (memory)", flush=True)
T0 = 30000
while T0 < TOP:
    r = window(state, T0); h = r['hearing']
    mi = "no map (first window)" if r['map_in'] is None else f"map in: reach {r['map_in']['reach']}x, look for gaps < {r['map_in']['look_for']:.2f}"
    print(f"window {T0:,}-{2*T0:,} | {mi} | start at reach {r['predicted_start']}x, tried " +
          ", ".join(f"{F}x: {c:.2f}" for F, c in r['tried'].items()) + f" | kept reach {r['reach']}x, provable {r['cost']:.2f} | "
          f"closest heard median {h['median']:.3f}, worst {h['worst']:.3f}, crowded {h['crowded']:.3f}, isolated {h['isolated']:.3f}, "
          f"missed at 0.15 {h['miss15']:.0%} | map out: look for gaps < {h['look_for']:.2f} | {r['seconds']}s", flush=True)
    tag = '' if CAP == 4.0e6 else f'_cap{CAP:.0e}'.replace('+', '')
    json.dump(state['history'], open(f'mapchain{tag}.json', 'w'), indent=1); np.save(f'mapchain_fins{tag}.npy', state['fins'])
    T0 *= 2
