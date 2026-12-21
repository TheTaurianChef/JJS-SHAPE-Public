# Paper 2's measure: what share of the PRIME PART can be wrong before the facet's positivity is lost.
# Q = P - Pi (pressure minus prime part). eta_1 = room(Q)/||Pi||; eta_2 = room(QoQ)/||2 QoPi|| (first-order, whitened).
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside, design, zside
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
orig = pside.primepowers
def build_split(x, w, T):
    Q, G = pside.build(x, w, T)
    pside.primepowers = lambda M: (np.zeros(0), np.zeros(0))
    P, _ = pside.build(x, w, T); pside.primepowers = orig
    return Q, P - Q, G
w = 1.0; rows = []
def one(T, x, zone):
    Q, Pi, G = build_split(x, w, T)
    S1, S2 = white(G), white(G**2)
    r1 = la.eigvalsh(S1.T @ Q @ S1)[0]; n1 = la.norm(S1.T @ Pi @ S1, 2)
    r2 = la.eigvalsh(S2.T @ (Q**2) @ S2)[0]; n2 = la.norm(S2.T @ (2*Q*Pi) @ S2, 2)
    e1, e2 = r1/n1, r2/n2
    rows.append(dict(T=float(T), zone=zone, eta1=float(e1), eta2=float(e2)))
    print(f'T {T:7.1f} ({zone}): prime part may be wrong by {100*e1:6.2f}% (plain), {100*e2:6.2f}% (squared)  x{e2/e1:.2f}', flush=True)
rng = np.random.default_rng(9)
for T in np.arange(300, 1601, 50.0):
    n = int(round(design.count_in_window(T, w))) + 1; one(T, design.designed_positions(n, w, rng), 'zeros known')
rng2 = np.random.default_rng(13)
for T in [2000., 2500., 3000., 3500., 4000.]:
    for rep in range(3):
        Tt = T + rng2.uniform(0, 50); n = int(round(design.count_in_window(Tt, w))) + 1; one(Tt, design.designed_positions(n, w, rng2), 'primes only')
json.dump(rows, open('paper2.json', 'w'), indent=1)
for z in ['zeros known', 'primes only']:
    R = [r for r in rows if r['zone'] == z]; e1 = np.array([r['eta1'] for r in R]); e2 = np.array([r['eta2'] for r in R])
    print(f'{z}: median {100*np.median(e1):.2f}% -> {100*np.median(e2):.2f}% ; weakest {100*e1.min():.2f}% -> {100*e2.min():.2f}% ; ratio median {np.median(e2/e1):.2f}')
