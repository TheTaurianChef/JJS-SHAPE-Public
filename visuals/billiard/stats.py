import json, numpy as np
lv = json.load(open("stadium_levels.json")); Z = json.load(open("../spectrum/data.json"))["zeros"]
def unfold(E):
    E = np.asarray(E); n = np.arange(1, len(E) + 1)
    X = np.vstack([E, np.sqrt(E), np.ones_like(E)]).T; c, *_ = np.linalg.lstsq(X, n, rcond=None); return X @ c
def spac(E, lo=30):
    u = unfold(E)[lo:]; s = np.diff(u); return s / s.mean()
uz = np.array([t / (2*np.pi) * np.log(t / (2*np.pi*np.e)) + 7/8 for t in Z]); sz = np.diff(uz); sz /= sz.mean()
# rectangle with sides 1 and golden-ish ratio, Dirichlet: E = pi^2 (m^2/Lx^2 + n^2/Ly^2)
Lx, Ly = 1.0, 0.5 * (1 + 5 ** .5) / 1.3
R = sorted(np.pi**2 * (m*m/Lx**2 + k*k/Ly**2) for m in range(1, 80) for k in range(1, 80))[:420]
S = dict(zeta=sz, rectangle=spac(R), stadium=spac(lv["0.0"]), stadium_magnet=spac(lv["12.0"]), magnet30=spac(lv["30.0"]), magnet60=spac(lv["60.0"]))
cdf = {"Poisson": lambda s: 1 - np.exp(-s), "GOE": lambda s: 1 - np.exp(-np.pi * s * s / 4),
       "GUE": lambda s: None}
from scipy.integrate import quad
gue_pdf = lambda s: 32 / np.pi**2 * s * s * np.exp(-4 * s * s / np.pi)
grid = np.linspace(0, 4, 2001); gue_c = np.concatenate([[0], np.cumsum((gue_pdf(grid[1:]) + gue_pdf(grid[:-1])) / 2 * np.diff(grid))])
cdf["GUE"] = lambda s: np.interp(s, grid, gue_c)
print(f"{'spectrum':16} {'n':>4} {'KS Poisson':>11} {'KS GOE':>8} {'KS GUE':>8}  small gaps (s<0.25)")
for k, s in S.items():
    ss = np.sort(s); emp = np.arange(1, len(ss) + 1) / len(ss)
    ks = {m: np.max(np.abs(emp - f(ss))) for m, f in cdf.items()}
    print(f"{k:16} {len(ss):4d} {ks['Poisson']:11.3f} {ks['GOE']:8.3f} {ks['GUE']:8.3f}  {np.mean(s < 0.25):.3f}")
print("expected share of gaps < 0.25: Poisson %.3f, GOE %.3f, GUE %.3f" % (cdf['Poisson'](0.25), cdf['GOE'](0.25), cdf['GUE'](0.25)))
json.dump({k: [round(float(x), 4) for x in v] for k, v in S.items()}, open("spacings.json", "w"))
