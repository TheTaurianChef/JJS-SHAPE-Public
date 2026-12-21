# Zeros of L(s, chi_-3) on the critical line up to height 240 (mpmath), checked against the Riemann-von Mangoldt count.
import numpy as np, mpmath as mp, json
mp.mp.dps = 18
chi = [0, 1, -1]
L = lambda t: mp.dirichlet(mp.mpf(.5) + 1j*t, chi)
# Hardy-type real function: L(1/2+it) * e^{i theta_chi(t)} is real for a real primitive odd character
def theta(t):  # q = 3, a = 1 (odd)
    return float(mp.im(mp.loggamma((mp.mpf(1.5) + 1j*t)/2)) + t/2*mp.log(3/mp.pi))
def Zc(t):
    v = L(t)*mp.exp(1j*theta(t)); return float(mp.re(v)), float(abs(mp.im(v)))
ts = np.arange(0.5, 240.0, 0.04)
vals = []; im = 0
for t in ts:
    r, i = Zc(t); vals.append(r); im = max(im, i/ (abs(r) + 1e-9) if abs(r) > 1e-3 else 0)
vals = np.array(vals)
zs = []
for k in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
    a, b = ts[k], ts[k+1]
    r = mp.findroot(lambda y: Zc(float(y))[0], (a, b), solver='anderson'); zs.append(float(r))
zs = np.array(sorted(zs))
N = lambda T: T/np.pi*np.log(3*T/(2*np.pi*np.e))/2 * 2  # zeros 0<gamma<T for q=3 approx: (T/2pi) log(qT/2pi e)
Nl = lambda T: T/(2*np.pi)*np.log(3*T/(2*np.pi*np.e)) + 0.0
print('found', len(zs), 'zeros up to 240; RvM estimate', round(Nl(240), 1), '; first few', zs[:6].round(4))
np.save('lzeros.npy', zs)
