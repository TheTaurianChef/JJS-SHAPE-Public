# The silences between twin primes: a patterned representation of nothing. (Jason Viera Sr., 29 Dec 2026)
import numpy as np, time
N = 10**9; t0 = time.time()
isp = np.ones(N + 3, bool); isp[:2] = False; isp[4::2] = False
for i in range(3, int((N + 3)**0.5) + 1, 2):
    if isp[i]: isp[i*i::2*i] = False
tw = np.nonzero(isp[:N - 1] & isp[2:N + 1])[0].astype(np.int64); del isp
tw = tw[tw >= 11]; print(f"twins (lower member, >=11) to 1e9: {len(tw)}  ({time.time()-t0:.0f}s)", flush=True)
# fair model: candidates n where n(n+2) has no prime factor <= 50, kept at random with prob = twin density / candidate density
ok = np.ones(N + 3, bool); ok[:11] = False
for l in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
    ok[0::l] = False; ok[l - 2::l] = False   # n = 0 or -2 mod l
cand = np.nonzero(ok[:N - 1])[0].astype(np.int64); del ok
# match local density: expected twins near n ~ 2 C2 / log^2 n ; candidates have density rho = prod (1-2/l) (1-1/2 for 2)
C2 = 0.6601618158; rho = 0.5 * np.prod([1 - 2 / l for l in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)])
rng = np.random.default_rng(3)
fake = cand[rng.random(len(cand)) < np.minimum(1, 2 * C2 / np.log(cand.astype(float))**2 / rho)]
print(f"model twins: {len(fake)}", flush=True)
out = {}
for name, x in (("real", tw), ("model", fake)):
    g = np.diff(x); xs = x[:-1].astype(float); u = g / (np.log(xs)**2 / (2 * C2))   # silence in units of the local mean
    out[name] = (g, u, xs)
    hist = np.histogram(u, bins=np.arange(0, 8.01, 0.25))[0] / len(u)
    lag = np.corrcoef(u[:-1], u[1:])[0, 1]
    mod30 = np.bincount((g % 30), minlength=30); top = {int(k): round(float(mod30[k] / len(g) * 100), 1) for k in np.argsort(-mod30)[:3]}
    rec, recs = 0, []
    for i in np.argsort(xs):
        pass
    gm = np.maximum.accumulate(g); idx = np.nonzero(np.diff(np.r_[0, gm]) > 0)[0]
    print(f"\n{name}: silences {len(g)}, mean {u.mean():.3f} (units), P(u>3) {np.mean(u > 3):.4f} [Poisson e^-3 = 0.0498], "
          f"P(u>5) {np.mean(u > 5):.5f} [e^-5 = 0.00674]")
    print(f"   rhythm (does a long silence follow a long one?): lag-1 correlation {lag:+.4f}")
    print(f"   silence length mod 30, top classes (% of silences): {top}")
    print(f"   record silences: {[(int(xs[i]), int(g[i])) for i in idx[-6:]]}")
np.save("experiments/silences_real.npy", out["real"][0]); np.save("experiments/silences_model.npy", out["model"][0])
# rhythm beyond lag 1, and the 'shape' difference real - model
r, m = out["real"][1], out["model"][1]
for L in (1, 2, 3, 5, 10):
    print(f"lag {L:2d}: real {np.corrcoef(r[:-L], r[L:])[0,1]:+.4f}   model {np.corrcoef(m[:-L], m[L:])[0,1]:+.4f}")
hr = np.histogram(r, bins=np.arange(0, 6.01, 0.5))[0] / len(r); hm = np.histogram(m, bins=np.arange(0, 6.01, 0.5))[0] / len(m)
print("shape real vs model (share per half-unit bin):"); print("  real ", np.round(hr, 4)); print("  model", np.round(hm, 4))
np.save("experiments/silences_units.npy", np.array([np.histogram(r, bins=np.arange(0,8.01,.1))[0], np.histogram(m, bins=np.arange(0,8.01,.1))[0]]))
