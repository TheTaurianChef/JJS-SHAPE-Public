import sys, math, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside, design
w = 1.0; L2 = math.log(2); out = []
def build_variant(x, T, drop2):
    pside._PP = None; LN, WT = pside.primepowers(math.exp(max(x) - min(x) + 2*w) + 3)
    if drop2:
        k = LN/L2; keep = ~(np.abs(k - np.round(k)) < 1e-9)
        pside._PP = (pside._PP[0], LN[keep], WT[keep])
    Q, G = pside.build(x, w, T); pside._PP = None
    return Q, G
def room(Q, G): return la.eigh(Q, G, eigvals_only=True)[0]
rng = np.random.default_rng(9)
for T in np.arange(300, 1601, 50.0):
    n = int(round(design.count_in_window(T, w))) + 1
    x = np.sort(design.designed_positions(n, w, rng))
    Q, G = build_variant(x, T, False); Qn, _ = build_variant(x, T, True)
    P2 = Qn - Q                                     # prime 2's part (added back when 2 is dropped)
    near = min(abs(T - 2*math.pi*k/L2) for k in range(int(T*L2/(2*math.pi)) - 1, int(T*L2/(2*math.pi)) + 3))
    r_full, r_no2 = room(Q, G), room(Qn, G)
    rec = dict(T=float(T), bumps=n, room_full=float(r_full), room_no2=float(r_no2), norm_P2=float(la.norm(P2, 2)),
               norm_Q=float(la.norm(Q, 2)), lattice_dist=float(near))
    out.append(rec)
    print(f"T {T:6.0f}: room with 2 {r_full:7.3f} | without 2 {r_no2:8.3f} | |2's part| {la.norm(P2,2):6.3f} | nearest lattice height 9.0647k at distance {near:5.2f}", flush=True)
json.dump(out, open('two.json', 'w'), indent=1)
a = np.array([[o['lattice_dist'], o['room_no2']] for o in out])
inside = a[:, 0] < math.pi
print(f"lattice height inside window (dist < pi): {inside.sum()} facets, negative without 2: {(a[inside,1] < 0).sum()}; outside: {(~inside).sum()}, negative: {(a[~inside,1] < 0).sum()}")
