# Zeros of L(s, chi_-d) for the Heegner numbers, to height 200, via the Hardy-type real function and sign changes.
import sys, numpy as np, mpmath as mp
mp.mp.dps = 15
def kron(d, n):
    n %= d
    if d == 4: return 0 if n % 2 == 0 else (1 if n % 4 == 1 else -1)
    if d == 8: return 0 if n % 2 == 0 else (1 if n % 8 in (1, 3) else -1)
    if n == 0: return 0
    return 1 if pow(n, (d - 1)//2, d) == 1 else -1          # (-d/n) = (n/d) for prime d = 3 mod 4
def run(d, H=200.0):
    chi = [kron(d, n) for n in range(d)]
    def Zc(t):
        th = float(mp.im(mp.loggamma((mp.mpf(1.5) + 1j*t)/2)) + t/2*mp.log(d/mp.pi))
        return float(mp.re(mp.dirichlet(mp.mpf(.5) + 1j*t, chi)*mp.exp(1j*th)))
    sp = 2*np.pi/np.log(d*H/(2*np.pi)); step = min(0.04, sp/12)
    ts = np.arange(0.3, H, step); v = np.array([Zc(t) for t in ts]); zs = []
    for k in np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]:
        zs.append(float(mp.findroot(Zc, (ts[k], ts[k+1]), solver='anderson')))
    zs = np.array(sorted(zs)); est = H/(2*np.pi)*np.log(d*H/(2*np.pi*np.e))
    np.save(f'lz_{d}.npy', zs); print(f'd={d}: {len(zs)} zeros to {H:.0f} (expected about {est:.1f}); first {zs[0]:.4f}', flush=True)
for d in map(int, sys.argv[1:]): run(d)
