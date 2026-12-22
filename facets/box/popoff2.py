import json, math, numpy as np
rows = json.load(open('twinbox.json'))['rows']; rng = np.random.default_rng(3)
sample = [rows[i] for i in rng.choice(len(rows), 1000, replace=False)]
dist, distr, nstray = [], [], 0
for c, ds, on, tot in sample:
    l = np.array([math.log((c + d)/(c - d))*c/2 for d in ds]); A, B = l[0] + l[3], l[1] + l[2]; P = 2*math.pi/abs(A - B)
    f = lambda z: np.cosh(z*l[0])*np.cosh(z*l[3]) - np.cosh(z*l[1])*np.cosh(z*l[2])
    fp = lambda z: l[0]*np.sinh(z*l[0])*np.cosh(z*l[3]) + l[3]*np.cosh(z*l[0])*np.sinh(z*l[3]) - l[1]*np.sinh(z*l[1])*np.cosh(z*l[2]) - l[2]*np.cosh(z*l[1])*np.sinh(z*l[2])
    t0 = np.arange(0.005, 2*math.pi, 0.25/max(A, B)); z = np.concatenate([0.3/max(A, B) + 1j*t0, 1.5/max(A, B) + 1j*t0])
    for _ in range(80): z = z - f(z)/fp(z)
    ok = (np.abs(f(z)) < 1e-9*np.abs(np.cosh(z*(l[0] + l[3])))) & (z.real > 1e-6) & (z.imag > 0) & (z.imag < 2*math.pi)
    zz = np.unique(np.round(z[ok], 7))
    nstray += len(zz)
    for r in zz:
        tt = r.imag; dist.append(abs(tt/P - round(tt/P))); u = rng.uniform(0, 2*math.pi); distr.append(abs(u/P - round(u/P)))
dist, distr = np.array(dist), np.array(distr)
print(f"1000 boxes: {nstray} stray zeros (right half) located | distance to nearest beat node, in node spacings: median {np.median(dist):.3f} vs random {np.median(distr):.3f}")
print(f"   within 0.1 of a node: {100*np.mean(dist < 0.1):.1f}% (random {100*np.mean(distr < 0.1):.1f}%) | within 0.05: {100*np.mean(dist < 0.05):.1f}% (random {100*np.mean(distr < 0.05):.1f}%)")
json.dump(dict(n=int(nstray), median=float(np.median(dist)), within01=float(np.mean(dist < 0.1)), within005=float(np.mean(dist < 0.05))), open('popoff.json', 'w'))
