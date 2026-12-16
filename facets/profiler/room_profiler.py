"""Room profiler (2026-12-15, Jason Viera Sr.: "we're losing room every time we do a calculation ... like a memory leak:
read through the errors"). For a facet of overlapping complex bumps (spacing 0.8, reach 1.1 log T) at each height T, take
its weakest direction v (the room = lowest eigenvalue of the zero-side form against the Gram matrix) and split the room
EXACTLY into one term per zero: room = sum_rho c_rho, c_rho = Re v*(a b^H + b a^H)/2 v / v*Gv.
Log: room vs height; the share of room by distance band (in mean zero gaps: < 1, 1-3, 3-8, > 8);
which band pushes the room down; and the link between room and the closest pair of zeros near T.
Zeros: visuals/zeros_400_4000.json (401.8 to 3999.5).  Usage: python3 room_profiler.py [step]"""
import sys, json, math, numpy as np, scipy.linalg as la
sys.path.insert(0, '../hearing')
from hear2 import Hc
G_all = np.array(json.load(open('../../visuals/zeros_400_4000.json')))
kap = lambda u: np.where(np.abs(u) >= 2, 0.0, ((2 - np.abs(u))*(1 + np.cos(np.pi*u)/2) + 3/(2*np.pi)*np.sin(np.pi*np.abs(u)))/4)
step = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
rows = []
for T in np.arange(450, 3950, step):
    L = math.log(T); sp = 0.8; n = 2
    while (n - 1)*sp + 2 < 1.1*L: n += 1
    x = sp*np.arange(n)[:, None]
    gam = G_all[np.abs(G_all - T) < 40]
    D = x - x.T; G = kap(D)*np.exp(-1j*T*D)
    terms = []
    for g in gam:
        Mz = np.zeros((n, n), complex)
        for z in (1j*g, -1j*g):
            a = np.exp(z*x[:, 0])*Hc(z, T); b = np.exp(-np.conj(z)*x[:, 0])*Hc(-np.conj(z), T)
            Mz += np.outer(a, np.conj(b))
        terms.append((Mz + Mz.conj().T)/2)
    M = sum(terms); w, V = la.eigh(M, G); v = V[:, 0]; nv = (np.conj(v) @ G @ v).real
    c = np.array([(np.conj(v) @ Mt @ v).real/nv for Mt in terms])
    gap = 2*math.pi/math.log(T/(2*math.pi)); dist = np.abs(gam - T)/gap
    bands = [c[dist < 1].sum(), c[(dist >= 1) & (dist < 3)].sum(), c[(dist >= 3) & (dist < 8)].sum(), c[dist >= 8].sum()]
    near = np.sort(gam[dist < 3]); mingap = np.min(np.diff(near))/gap if len(near) > 1 else np.nan
    rows.append(dict(T=float(T), n=n, room=float(w[0]), bands=[float(b) for b in bands], mingap=float(mingap),
                     neg=[float(-c[(dist >= lo) & (dist < hi)].clip(max=0).sum()) for lo, hi in ((0, 1), (1, 3), (3, 8), (8, 1e9))]))
json.dump(rows, open('room_profiler.json', 'w'))
R = np.array([r['room'] for r in rows]); Ts = np.array([r['T'] for r in rows]); B = np.array([r['bands'] for r in rows])
Ng = np.array([r['neg'] for r in rows]); mg = np.array([r['mingap'] for r in rows])
print(f"{len(rows)} heights, step {step}")
for lo, hi in ((450, 1000), (1000, 2000), (2000, 3000), (3000, 3950)):
    s = (Ts >= lo) & (Ts < hi)
    print(f"T {lo}-{hi}: room median {np.median(R[s]):.3e}, 10th pct {np.percentile(R[s], 10):.3e}; bumps {rows[np.argmax(s)]['n']}"
          f" | band totals (<1, 1-3, 3-8, >8 gaps): " + ", ".join(f"{np.median(B[s, k]):+.3e}" for k in range(4)))
print("\nwho pulls the room DOWN (median negative pull by band, all heights): " + ", ".join(f"{np.median(Ng[:, k]):.3e}" for k in range(4)))
ok = ~np.isnan(mg); rho = np.corrcoef(np.log(R[ok].clip(1e-300)), mg[ok])[0, 1]
q = np.percentile(mg[ok], [10, 90])
print(f"closest pair within 3 gaps vs room: corr(log room, closest gap) = {rho:.2f}; median room when closest gap < {q[0]:.2f}: "
      f"{np.median(R[ok][mg[ok] < q[0]]):.3e}, when > {q[1]:.2f}: {np.median(R[ok][mg[ok] > q[1]]):.3e}")
worst = np.argsort(R)[:5]
print("five tightest heights: " + "; ".join(f"T {Ts[i]:.0f} room {R[i]:.2e} closest gap {mg[i]:.2f}" for i in worst))
