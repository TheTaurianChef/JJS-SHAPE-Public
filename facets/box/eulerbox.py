import mpmath as mp, numpy as np, json
mp.mp.dps = 30
E = lambda p, s: 1/(1 - mp.power(p, -s))
det = lambda s: E(2, s)*E(3, s) - E(7, s)*E(5, s)
# zeros of det = zeros of N(s) = (1-5^-s)(1-7^-s) - (1-2^-s)(1-3^-s) = 2^-s + 3^-s - 5^-s - 6^-s - 7^-s + 35^-s
N = lambda s: sum(c*mp.power(n, -s) for c, n in ((1, 2), (1, 3), (-1, 5), (-1, 6), (-1, 7), (1, 35)))
for s in (1, 2): print(f"det at s={s}: {mp.nstr(det(s), 10)} = {mp.identify(det(s))}")
print("check identity at s=0.3+5i:", mp.nstr(abs(N(mp.mpc(0.3, 5)) - (det(mp.mpc(0.3, 5))*(1-mp.power(2,-mp.mpc(0.3,5)))*(1-mp.power(3,-mp.mpc(0.3,5)))*(1-mp.power(5,-mp.mpc(0.3,5)))*(1-mp.power(7,-mp.mpc(0.3,5))))), 3))
roots = []
for t0 in np.arange(0.2, 60, 0.25):
    for s0 in (-1.0, -0.5, 0.0, 0.5, 1.0):
        try: r = mp.findroot(N, mp.mpc(s0, t0), tol=1e-25, maxsteps=80)
        except Exception: continue
        scale = max(abs(mp.power(n, -r)) for n in (2, 3, 5, 6, 7, 35))
        if 0 < r.imag < 60 and abs(N(r))/scale < 1e-20 and all(abs(r - q) > 1e-8 for q in roots): roots.append(r)
roots.sort(key=lambda z: float(z.imag)); re = np.array([float(z.real) for z in roots])
print(f"zeros with 0 < height < 60: {len(roots)} | real parts from {re.min():.3f} to {re.max():.3f}, mean {re.mean():.3f} | on 1/2 (within 0.01): {int(np.sum(abs(re-0.5)<0.01))}")
print("first ten:", [f"{float(z.real):.3f}{float(z.imag):+.3f}i" for z in roots[:10]])
json.dump([[float(z.real), float(z.imag)] for z in roots], open('eulerbox.json', 'w'))
