import numpy as np, json, math
exec(open('boxmirror.py').read().split("def D(u)")[0])
out = {}
for k in (1, 2, 3):
    def D(u, k=k):
        u = np.asarray(u, complex); E = (np.exp(u[..., None, None]*Lk) + np.exp(-u[..., None, None]*Lk))**k
        return np.linalg.det(E)
    T = 60.0; t = np.arange(1e-4, T, 2e-4); v = D(1j*t).real
    on = int(np.sum(np.sign(v[:-1]) != np.sign(v[1:])))
    def count(a, b, n=600000):
        z = np.concatenate([a + 1e-4j + (b - a)*np.linspace(0, 1, n), b + 1j*(1e-4 + (T - 1e-4)*np.linspace(0, 1, n)),
                            b + 1j*T - (b - a)*np.linspace(0, 1, n), a + 1j*(T - (T - 1e-4)*np.linspace(0, 1, n))])
        ph = np.unwrap(np.angle(D(z))); return (ph[-1] - ph[0])/(2*math.pi)
    tot = count(-1.0, 1.0)
    out[k] = dict(total=float(tot), on=on)
    print(f"square^{k}: zeros to height 60: {tot:.0f} | exactly on the line: {on} ({100*on/tot:.1f}%) | off the line: {tot - on:.0f}", flush=True)
json.dump(out, open('boxtensor.json', 'w'), indent=1)
