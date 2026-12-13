"""An evenly laid-out net of directions ("picket fence"): knots are polynomials whose n-1 roots are evenly spaced on the
unit circle at the mean zero spacing (angle step Delta = sp * 2 pi / log(T/2 pi), fixed per window), the fence slid by
an offset theta0 over one step in M even steps; optionally spacing scaled by 0.9 / 1.0 / 1.1.
  hearing : nearest zero planted at 1/2 + delta; heard if ANY knot's form goes negative
  cost    : (a) naive union bound = sum of the knots' Montgomery-Vaughan shares
            (b) Sobolev bound along the slide: E sup_theta |f|^2 <= (1/l) int E|f|^2 + 2 sqrt(int E|f|^2) sqrt(int E|f'|^2),
                each E from Montgomery-Vaughan, divided by the smallest pressure on the net
            (c) empirical: mean over heights of max over knots |p|^2, against one knot's mean |p|^2
Usage: python3 net.py T_lo T_hi spacing [heights] [M]"""
import sys, math, numpy as np
M = int(sys.argv[5]) if len(sys.argv) > 5 else 16
sys.argv = sys.argv[:5]
import fixeddir as F
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); H = F.Thi - F.Tlo
def knot(theta0, scale=1.0):
    j = np.arange(F.n - 1) - (F.n - 2)/2; roots = np.exp(1j*(theta0 + j*Dl*scale))
    v = np.conj(np.poly(roots)[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
def coef(v):
    an = np.einsum('k,kln,l->n', np.conj(v), F.A, v); bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v)
    return np.concatenate([F.WT*an, F.WT*bn])
f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs)); wMV = (1 + 3*math.pi/(H*dd))
MV = lambda c: np.sum(np.abs(c[o])**2*wMV)
th = np.linspace(-Dl/2, Dl/2, M, endpoint=False)
for scales in ((1.0,), (0.9, 1.0, 1.1)):
    knots = [knot(t, s) for s in scales for t in th]
    q = lambda v, Mx: (np.conj(v) @ Mx @ v).real
    heard = [np.mean([min(q(v, Mx) for v in knots) < 0 for Mx in F.Md[d]]) for d in F.deltas]
    print(f"T in [{F.Tlo:g},{F.Thi:g}], n = {F.n}, net: {M} offsets x spacing {scales} = {len(knots)} knots; heard at delta " + " ".join(f"{d}:{h:.2f}" for d, h in zip(F.deltas, heard)))
# cost along the 1-parameter slide (spacing 1.0)
knots = [knot(t) for t in th]; cs = [coef(v) for v in knots]
pis = np.array([[q(v, M0) - q(v, P) for M0, P in zip(F.M0, F.Ps)] for v in knots]); pimin = pis.min()
mv = np.array([MV(c) for c in cs]); dth = Dl/M
mvd = np.array([MV((cs[(i+1) % M] - cs[i])/dth) for i in range(M)])   # periodic: the slide by one step maps the fence to itself up to its ends
I0, I1 = np.sum(mv)*dth, np.sum(mvd)*dth
sob = I0/Dl + 2*math.sqrt(I0*I1)
p = np.array([[q(v, P) for P in F.Ps] for v in knots])
print(f"  pressure on the net: min {pimin:.3f}; one knot MV share {np.mean(mv)/pimin**2:.3f}")
print(f"  (a) union over {M} knots: {np.sum(mv)/pimin**2:.2f}   (b) Sobolev along the slide: {sob/pimin**2:.3f}   (c) empirical E max|p|^2 / E|p|^2 = {np.mean(np.max(p**2, 0))/np.mean(p**2):.2f}")
