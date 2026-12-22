import sys, math, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside, design
w = 1.0; PR = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
def part(x, T, p):                        # p's prime-power part, as added back when p is dropped
    x = np.sort(x); dl = x[:, None] - x[None, :]; ud, inv = np.unique(np.round(np.abs(dl), 12), return_inverse=True)
    lp = math.log(p); top = max(x) - min(x) + 2*w; ks = np.arange(1, int(top/lp) + 2)
    LN = ks*lp; WT = lp/np.exp(LN/2); acc = np.zeros(len(ud))
    for i, s in enumerate(ud):
        acc[i] = np.sum(WT*pside.K(LN - s, w, T))
        if s < 2*w: acc[i] += np.sum(WT*pside.K(LN + s, w, T))
    return acc[inv].reshape(len(x), len(x))
rng = np.random.default_rng(9); rows = []
for T in np.arange(300, 1601, 20.0):
    n = int(round(design.count_in_window(T, w))) + 1
    x = np.sort(design.designed_positions(n, w, rng)); Q, G = pside.build(x, w, T)
    r0 = la.eigh(Q, G, eigvals_only=True)[0]
    parts = {p: part(x, T, p) for p in PR}
    ch = {p: la.eigh(Q + parts[p], G, eigvals_only=True)[0] - r0 for p in PR}
    # cumulative: drop all primes up to y
    cum = {}; acc = np.zeros_like(Q)
    for p in PR:
        acc = acc + parts[p]; cum[p] = la.eigh(Q + acc, G, eigvals_only=True)[0]
    rows.append(dict(T=float(T), room=float(r0), change={str(p): float(ch[p]) for p in PR}, room_without_upto={str(p): float(cum[p]) for p in PR}))
    print(f"T {T:6.0f} room {r0:.3f} | change drop 2,3,5: {ch[2]:+.3f} {ch[3]:+.3f} {ch[5]:+.3f}", flush=True)
json.dump(rows, open('combs.json', 'w'), indent=1)
T = np.array([r['T'] for r in rows]); room = np.array([r['room'] for r in rows])
print('\nper prime: corr(room change when p dropped, cos(T log p)) and amplitude (regression slope)')
res = {}
for p in PR:
    c = np.array([r['change'][str(p)] for r in rows]); ph = np.cos(T*math.log(p))
    res[p] = (np.corrcoef(c, ph)[0, 1], np.polyfit(ph, c, 1)[0], np.std(c))
    print(f"  p {p:2d}: corr {res[p][0]:+.2f}  amplitude {res[p][1]:+.3f}  spread {res[p][2]:.3f}")
print('\ncombined: corr(room, - sum_{p<=y} predicted tilt) i.e. how much the primes up to y explain the room pattern')
for y in PR:
    pred = sum(-res[p][1]*np.cos(T*math.log(p)) for p in PR if p <= y)
    print(f"  y {y:2d}: corr(room, prime rhythms) {np.corrcoef(room, pred)[0,1]:+.2f}")
