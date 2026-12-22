import sys, numpy as np, mpmath as mp
mp.mp.dps = 18
q = int(sys.argv[1]); H = float(sys.argv[2])
def leg5(n): return [0, 1, -1, -1, 1][n % 5]
def chim3(n): return [0, 1, -1][n % 3]
chi = {5: [leg5(n) for n in range(5)], 15: [chim3(n)*leg5(n) for n in range(15)]}[q]
a = 0 if chi[q - 1] == 1 else 1
def Z(t):
    th = mp.im(mp.loggamma((mp.mpf(0.5) + a + 1j*t)/2)) + t/2*mp.log(q/mp.pi)
    return float(mp.re(mp.dirichlet(mp.mpf(0.5) + 1j*t, chi)*mp.exp(1j*th)))
ts = np.arange(0.3, H, 0.04); v = np.array([Z(t) for t in ts]); zs = []
for k in np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]:
    zs.append(float(mp.findroot(lambda y: Z(float(y)), (ts[k], ts[k+1]), solver='anderson')))
zs = np.array(sorted(zs)); NL = lambda T: T/(2*np.pi)*np.log(q*T/(2*np.pi*np.e))
print(q, 'parity', a, 'zeros found', len(zs), 'RvM', round(NL(H), 1), 'first', zs[:4].round(4)); np.save(f'lz_{q}.npy', zs)
