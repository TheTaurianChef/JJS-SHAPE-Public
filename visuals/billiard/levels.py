"""Quantum levels of a quarter stadium (r = 1, straight half-length a = 1), Dirichlet, 5-point finite differences, with and without a
magnetic field (Peierls phases, Landau gauge A = (-B y, 0)). Unfold by a smooth fit of the staircase; compare spacing statistics. 2026-12-19."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, json, time, sys
h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.012
a, r = 1.0, 1.0
xs = np.arange(h, a + r, h); ys = np.arange(h, r, h)
def inside(x, y): return (x <= a and y < r) or ((x - a) ** 2 + y ** 2 < r * r)
idx = -np.ones((len(xs), len(ys)), int); pts = []
for i, x in enumerate(xs):
    for j, y in enumerate(ys):
        if inside(x, y): idx[i, j] = len(pts); pts.append((i, j))
n = len(pts); print("grid points", n, flush=True)
def H(B):
    rows, cols, vals = [], [], []
    for k, (i, j) in enumerate(pts):
        rows.append(k); cols.append(k); vals.append(4 / h / h)
        y = ys[j]
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ii, jj = i + di, j + dj
            if 0 <= ii < len(xs) and 0 <= jj < len(ys) and idx[ii, jj] >= 0:
                ph = np.exp(-1j * B * y * h * di) if di else 1.0
                rows.append(k); cols.append(idx[ii, jj]); vals.append(-ph / h / h)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=complex if B else float)
out = {}
for B in [float(b) for b in sys.argv[2].split(",")]:
    t = time.time(); ev = np.sort(sla.eigsh(H(B), k=420, sigma=0, which="LM", return_eigenvectors=False).real)
    out[str(B)] = ev.tolist(); print(f"B={B}: {len(ev)} levels in {time.time()-t:.0f}s, E1={ev[0]:.3f}", flush=True)
old = json.load(open("stadium_levels.json")); old.update(out); json.dump(old, open("stadium_levels.json", "w"))
