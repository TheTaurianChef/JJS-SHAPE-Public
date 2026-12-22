import sys, math, json, itertools, numpy as np, scipy.linalg as la
src = open('peel.py').read().split("sets = {")[0]; exec(src)
subsets = [s for r in range(5) for s in itertools.combinations([2, 3, 5, 7], r)]
rules = ['plain', 'phase {2,3}', 'phase {2,3,5,7}', 'room-pick']
res = {k: dict(R=[], D=[], C=[], chosen=[]) for k in rules}
rng = np.random.default_rng(9)
for T in np.arange(300, 1601, 50.0):
    n = int(round(design.count_in_window(T, w))) + 1
    x = np.sort(np.asarray(design.designed_positions(n, w, rng))); G = zside.gram([(x, T)], w)
    Q = Qline(Z0, x, w, T); g = Z0[np.argmin(abs(Z0 - T))]; parts = {p: part(x, T, p) for p in (2, 3, 5, 7)}
    rooms = {s: la.eigh(Q + sum((parts[p] for p in s), np.zeros_like(Q)), G, eigvals_only=True)[0] for s in subsets}
    choice = {'plain': (), 'phase {2,3}': tuple(p for p in (2, 3) if math.cos(T*math.log(p)) > 0),
              'phase {2,3,5,7}': tuple(p for p in (2, 3, 5, 7) if math.cos(T*math.log(p)) > 0),
              'room-pick': max(subsets, key=lambda s: rooms[s])}
    for name, s in choice.items():
        Qp = Q + sum((parts[p] for p in s), np.zeros_like(Q)); e0 = rooms[s]
        r = lambda dd: la.eigh(Qp + Qplant(g, dd, x, w, T), G, eigvals_only=True)[0]; dc = None
        if e0 > 0 and r(0.45) < 0:
            lo, hi = 1e-4, 0.45
            for _ in range(24):
                m = (lo + hi)/2
                if r(m) < 0: hi = m
                else: lo = m
            dc = hi
        res[name]['R'].append(e0); res[name]['chosen'].append(list(s))
        if dc: res[name]['D'].append(dc); res[name]['C'].append(e0/dc**2)
out = {}
for name, v in res.items():
    R = np.array(v['R'])
    out[name] = dict(room_median=float(np.median(R)), room_min=float(R.min()), negative=int((R < 0).sum()), d=float(np.median(v['D'])),
                     heard=len(v['D']), ratio=float(np.median(v['C'])), chosen=v['chosen'])
    o = out[name]
    print(f"{name:16s}: room median {o['room_median']:.3f} min {o['room_min']:+.3f} (neg {o['negative']}) | heard {o['heard']}/27 at d {o['d']:.3f} | room/d^2 {o['ratio']:.1f}", flush=True)
json.dump(out, open('peelsel.json', 'w'), indent=1)
