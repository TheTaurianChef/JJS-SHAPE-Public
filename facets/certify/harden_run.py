"""Certify hardened facets: same 300 windows as run.py, gaps tuned (prime side, RH-free) to maximise room.
A tuned facet is kept only if it still hears the nearest zero planted off the line; otherwise the designed gaps stay.
Usage: python3 harden_run.py i0 i1 out.json"""
import sys, json, time, math, numpy as np, os
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, '..'))
import certify as C, design as D, pside, zside
from scipy.optimize import minimize
from flint import arb
w = 1.0; out = []; fn = sys.argv[3]
for i in range(int(sys.argv[1]), int(sys.argv[2])):
    T = 20.0 + 2*math.pi*i; rng = np.random.default_rng(1000+i)
    n = int(round(D.count_in_window(T, w))) + 1
    x0 = np.array([float(v) for v in D.designed_positions(n, w, rng)]) if n > 1 else np.array([0.0])
    t = time.time(); x = x0; tuned = False
    if n > 1:
        g0 = np.diff(x0)
        room = lambda g: pside.room(*pside.build(np.concatenate([[0], np.cumsum(g)]), w, T))
        f = lambda g: 1e3 if np.any(g < 1.6) or np.any(g > 3.4) else -room(g)
        res = minimize(f, g0, method='Nelder-Mead', options={'maxfev': 40, 'xatol': 1e-3, 'fatol': 1e-4})
        x1 = np.concatenate([[0], np.cumsum(res.x)])
        if -res.fun > room(g0) and T + math.pi < 1981:
            j = int(np.argmin(np.abs(zside.Z - T)))
            if zside.delta_crit([(x1, T)], w, j) is not None: x, tuned = x1, True
    Q, G = C.build([float(v) for v in x], arb(w), arb(T))
    r = C.float_room(Q, G); cert = None
    for fr in (0.98, 0.9, 0.75, 0.5):
        rr = float(f'{fr*r:.3g}')
        if rr > 0 and C.certify(Q, G, arb(rr)): cert = rr; break
    out.append(dict(i=i, T=T, window=[T-math.pi, T+math.pi], bumps=n, positions=[float(v) for v in x], hardened=tuned,
                    room_float=r, certified=cert, seconds=time.time()-t))
    print(f"facet {i}: T={T:.2f} bumps {n} hardened {tuned} room {r:.4f} certified >= {cert} ({time.time()-t:.0f}s)", flush=True)
    json.dump(out, open(fn, 'w'), indent=1)
