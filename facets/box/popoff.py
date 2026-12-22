import json, math, numpy as np, mpmath as mp
rows = json.load(open('twinbox.json'))['rows']
def lams(c, ds): return [math.log((c + d)/(c - d))*c/2 for d in ds]
pred, obs = [], []
for c, ds, on, tot in rows:
    l = lams(c, ds); A, B = l[0] + l[3], l[1] + l[2]
    nodes = int(math.floor(2*math.pi*abs(A - B)/(2*math.pi)))     # beat nodes t_k = 2pi k/|A-B| with 0 < t_k < 2pi
    pred.append(2*abs(A - B)); obs.append(tot - on)
pred, obs = np.array(pred), np.array(obs)
print(f"off-line zeros per turn: observed mean {obs.mean():.2f}; predicted 2|A-B| mean {pred.mean():.2f}; correlation {np.corrcoef(pred, obs)[0,1]:.3f}")
k = np.polyfit(pred, obs, 1); print(f"   fit: observed = {k[0]:.3f} x predicted + {k[1]:.2f}")
# locations for a sample
mp.mp.dps = 25; rng = np.random.default_rng(3); sample = [rows[i] for i in rng.choice(len(rows), 300, replace=False)]
dist, distr = [], []
for c, ds, on, tot in sample:
    l = [mp.mpf(x) for x in lams(c, ds)]; A, B = l[0] + l[3], l[1] + l[2]; P = 2*mp.pi/abs(A - B)
    f = lambda z: mp.cosh(z*l[0])*mp.cosh(z*l[3]) - mp.cosh(z*l[1])*mp.cosh(z*l[2])
    found = []
    tgrid = np.arange(0.01, 2*math.pi, 0.5/max(float(A), float(B)))
    for t0 in tgrid:
        try: r = mp.findroot(f, mp.mpc(0.05, t0))
        except Exception: continue
        if abs(r.real) > 1e-7 and r.real > 0 and 0 < r.imag < 2*math.pi and abs(f(r)) < 1e-15 and all(abs(r - q) > 1e-8 for q in found): found.append(r)
    for r in found:
        tt = float(r.imag); dist.append(abs(tt/float(P) - round(tt/float(P))))
        u = rng.uniform(0, 2*math.pi); distr.append(abs(u/float(P) - round(u/float(P))))
dist, distr = np.array(dist), np.array(distr)
print(f"stray zeros located in 300 boxes: {len(dist)} | distance to nearest beat node (in node spacings): median {np.median(dist):.3f} vs random {np.median(distr):.3f} (uniform = 0.25)")
print(f"   share within 0.1 node spacing: {100*np.mean(dist < 0.1):.1f}% vs random {100*np.mean(distr < 0.1):.1f}%")
json.dump(dict(fit=list(k), corr=float(np.corrcoef(pred, obs)[0,1]), dist_median=float(np.median(dist)), within01=float(np.mean(dist < 0.1))), open('popoff.json', 'w'))
