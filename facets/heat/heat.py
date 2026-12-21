import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../snowflake'); import zside, design
Z0 = zside.Z.copy(); G = Z0[-1]
def vel(g):
    D = g[:, None] - g[None, :]; np.fill_diagonal(D, np.inf)
    v = 0.5*(1/D).sum(1) + 0.5*(1/(g[:, None] + g[None, :])).sum(1)          # mirror zeros at -gamma_j
    v += 0.5*(-2*g*(np.log(G/(2*np.pi)) + 1)/(2*np.pi*G))                       # smooth tail beyond the last zero
    return v
def flow(t_end, dt):
    g = Z0.copy(); t = 0.0; steps = int(round(abs(t_end)/dt)); h = np.sign(t_end)*dt; mind = []
    for _ in range(steps):
        k1 = vel(g); k2 = vel(g + h/2*k1); k3 = vel(g + h/2*k2); k4 = vel(g + h*k3)
        g = g + h/6*(k1 + 2*k2 + 2*k3 + k4); t += h
        gaps = np.diff(g[50:1450]); mind.append((t, float(gaps.min()), int(np.argmin(gaps)) + 50))
        if gaps.min() < 1e-4: break
    return g, mind
mid = slice(200, 1300)
def spread(g):
    from scipy.special import loggamma
    Ns = lambda x: (np.imag(loggamma(0.25 + 0.5j*x)) - 0.5*x*np.log(np.pi))/np.pi + 1
    s = np.diff(Ns(g[mid])); s = s/s.mean(); return float(s.std()), float(np.mean(s < 0.25)), float(s.min())
out = {'forward': {}, 'backward': None}
for T_ in [0.0, 0.05, 0.1, 0.2, 0.4]:
    g, _ = flow(T_, 0.002) if T_ else (Z0, None)
    out['forward'][T_] = dict(zeros=g.tolist(), spread=spread(g))
    print(f't = {T_:4.2f}: spacing spread {spread(g)[0]:.3f}, near-collisions {100*spread(g)[1]:.1f}%, smallest gap {spread(g)[2]:.3f}', flush=True)
g, mind = flow(-0.2, 0.0002)
tc, dmin, kc = mind[-1]
print(f'backward: smallest gap reaches {dmin:.2e} at t = {tc:.4f}, between zeros {kc} and {kc+1} (gamma = {Z0[kc]:.3f}, {Z0[kc+1]:.3f})', flush=True)
out['backward'] = dict(t=tc, k=kc, gammas=[float(Z0[kc]), float(Z0[kc+1])], track=mind[::10])
json.dump(out, open('heat.json', 'w'))
