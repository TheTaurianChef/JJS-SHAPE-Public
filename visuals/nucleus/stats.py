import json, numpy as np
from levels import swave
from mpmath import mp
Z = np.array(json.load(open("../spectrum/data.json"))["zeros"])
def unfold_zeros(t): return t/(2*np.pi)*np.log(t/(2*np.pi*np.e)) + 7/8
def unfold_lin(E):  # constant mean spacing: fit staircase N(E) with a line
    a, b = np.polyfit(E, np.arange(len(E)), 1); return a*E + b
er, _ = swave("Er166", 6000); er = er[er[:, 2] < 0.5][:, 0]
th, _ = swave("Th232", 4000); th = th[th[:, 2] < 0.5][:, 0]
L = {"Er-166 (measured)": unfold_lin(er), "Th-232 (measured)": unfold_lin(th), "zeta zeros": unfold_zeros(Z)}
rng = np.random.default_rng(7); L["random (Poisson)"] = np.sort(rng.uniform(0, 300, 300))
from scipy.special import erf
cdf = {"Poisson": lambda s: 1-np.exp(-s), "GOE": lambda s: 1-np.exp(-np.pi*s*s/4),
       "GUE": lambda s: erf(2*s/np.sqrt(np.pi)) - 4*s/np.pi*np.exp(-4*s*s/np.pi)}
def d3(x, Lw=10, n=400):  # Dyson-Mehta stiffness on windows of length Lw
    out = []
    for a in np.linspace(x[0], x[-1]-Lw, n):
        m = (x >= a) & (x < a+Lw); xs = x[m]; k = np.arange(1, len(xs)+1)
        if len(xs) < 3: continue
        A = np.vstack([xs, np.ones_like(xs)]).T; c, *_ = np.linalg.lstsq(A, k, rcond=None)
        g = np.linspace(a, a+Lw, 400); N = np.searchsorted(xs, g, side='right'); out.append(np.mean((N - (c[0]*g+c[1]))**2))
    return float(np.mean(out))
res = {}
for k, x in L.items():
    s = np.diff(x); s = s/s.mean(); ss = np.sort(s); emp = np.arange(1, len(ss)+1)/len(ss)
    ks = {m: float(np.max(np.abs(emp - f(ss)))) for m, f in cdf.items()}
    res[k] = dict(n=len(x), ks=ks, small=float(np.mean(s < 0.25)), d3=d3(x), s=s.tolist(), x=(x - x[0]).tolist())
    print(f"{k:20s} n={len(x):3d}  KS Poisson {ks['Poisson']:.3f}  GOE {ks['GOE']:.3f}  GUE {ks['GUE']:.3f}   gaps<0.25: {res[k]['small']:.3f}   stiffness(10): {res[k]['d3']:.3f}")
L10 = 10; print("theory stiffness(10): Poisson %.3f  GOE %.3f  GUE %.3f" % (L10/15, (np.log(2*np.pi*L10)+0.5772-1.25-np.pi**2/8)/np.pi**2, (np.log(2*np.pi*L10)+0.5772-1.25)/(2*np.pi**2)))
json.dump(dict(res=res, er_eV=er.tolist(), th_eV=th.tolist()), open("nucleus.json", "w"))
# number variance: variance of how many levels fall in a window of length Lw
Ls = np.linspace(0.25, 6, 24)
for k, x in L.items():
    xx = np.array(res[k]["x"]); xx = xx / np.mean(np.diff(xx))
    v = []
    for Lw in Ls:
        a = np.linspace(0, xx[-1] - Lw, 2000); c = np.searchsorted(xx, a + Lw) - np.searchsorted(xx, a); v.append(float(np.var(c)))
    res[k]["nv"] = v
    print(k, "variance at L=5: %.2f" % v[np.argmin(abs(Ls-5))])
g = 0.5772156649
th = {"Poisson": Ls.tolist(), "GOE": (2/np.pi**2*(np.log(2*np.pi*Ls)+g+1-np.pi**2/8)).tolist(), "GUE": (1/np.pi**2*(np.log(2*np.pi*Ls)+g+1)).tolist()}
print("theory L=5: GOE %.2f GUE %.2f Poisson 5" % (th["GOE"][-5], th["GUE"][-5]))
for k in res: res[k].pop("d3", None)

out = dict(sets=[dict(name=k, **{kk: vv for kk, vv in res[k].items()}) for k in res], Ls=Ls.tolist(), nvth=th, er_eV=[round(e, 2) for e in er])
open("data_inline.js", "w").write("const D=" + json.dumps(out, separators=(",", ":")) + ";")
