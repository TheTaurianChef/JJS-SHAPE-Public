"""A few eigenmodes of the FULL stadium (Dirichlet, h = 0.025) sampled on a 64 x 32 grid for the 3D page (2026-12-19)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, json
h = 0.025; xs = np.arange(-2 + h, 2, h); ys = np.arange(-1 + h, 1, h)
inside = lambda x, y: (abs(x) <= 1 and abs(y) < 1) or ((abs(x) - 1) ** 2 + y * y < 1)
idx = -np.ones((len(xs), len(ys)), int); pts = []
for i, x in enumerate(xs):
    for j, y in enumerate(ys):
        if inside(x, y): idx[i, j] = len(pts); pts.append((i, j))
n = len(pts); r, c, v = [], [], []
for k, (i, j) in enumerate(pts):
    r.append(k); c.append(k); v.append(4 / h / h)
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ii, jj = i + di, j + dj
        if 0 <= ii < len(xs) and 0 <= jj < len(ys) and idx[ii, jj] >= 0: r.append(k); c.append(idx[ii, jj]); v.append(-1 / h / h)
Hm = sp.csr_matrix((v, (r, c)), shape=(n, n))
ev, V = sla.eigsh(Hm, k=160, sigma=0, which="LM"); o = np.argsort(ev); ev, V = ev[o], V[:, o]
pick = [0, 4, 11, 27, 63, 120, 159]; GX, GY = 64, 32; out = []
for m in pick:
    psi = np.zeros((len(xs), len(ys)))
    for k, (i, j) in enumerate(pts): psi[i, j] = V[k, m]
    psi /= np.abs(psi).max()
    gx = np.linspace(-2, 2, GX); gy = np.linspace(-1, 1, GY); g = []
    for y in gy:
        for x in gx:
            i = int(round((x + 2) / h)) - 1; j = int(round((y + 1) / h)) - 1
            g.append(round(float(psi[i, j]), 2) if 0 <= i < len(xs) and 0 <= j < len(ys) and idx[i, j] >= 0 else 0)
    out.append(dict(n=m + 1, E=round(float(ev[m]), 2), g=g))
json.dump(dict(GX=GX, GY=GY, modes=out), open("modes.json", "w"), separators=(",", ":"))
print("modes", [(o["n"], o["E"]) for o in out], "size", len(json.dumps(out)))
