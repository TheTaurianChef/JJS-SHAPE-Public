"""Jason's combination: inverse Euler product x (primes / gaps) x weight, on the red shells along the weak direction.
 G(T) = sum_{p red} (p / g_p) p^{-1/2} k_p(T)   (g_p = gap to the next prime; (s-1) t^2 dropped, a rescaling)
 F(T) = M(1/2 + iT) G(T),  M(s) = sum_{m<=y} mu(m) m^{-s} (1 - log m/log y)  (1/zeta, cut at y = 12)
Compared with the plain red shell R(T) = sum_{p red} log p k_p(T): relative swing (sd / rms), and correlation with the
room (the zeros' signature) and with R itself. Also the spread of the gap factor (log p)/g_p.
Usage: python3 inverse.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open('primealong.py').read().split("thetas = ")[0])
lo, hi = int(math.ceil(math.sqrt(Tlo))), int(Tlo**0.9)
sv = np.ones(hi + 200, bool); sv[:2] = False
for p in range(2, int((hi + 200)**.5) + 1):
    if sv[p]: sv[p*p::p] = False
ps = np.nonzero(sv)[0]; P = ps[(ps >= lo) & (ps <= hi)]; nxt = ps[np.searchsorted(ps, P) + 1]; gp = nxt - P
lp = np.log(P.astype(float)); An = kap(lp[None, None, :] - D[:, :, None]); Bn = kap(-lp[None, None, :] - D[:, :, None])
def kern(v, T):
    al = np.einsum('k,kln,l->n', np.conj(v), An, v); be = np.einsum('k,kln,l->n', np.conj(v), Bn, v)
    return -(np.exp(1j*T*lp)*al + np.exp(-1j*T*lp)*be).real/np.sqrt(P)
y = 12; mu = {1: 1, 2: -1, 3: -1, 5: -1, 6: 1, 7: -1, 10: 1, 11: -1}
Mz = lambda T: sum(c*m**complex(-0.5, -T)*(1 - math.log(m)/math.log(y)) for m, c in mu.items())
rows = []
for T in np.linspace(Tlo, Thi, NH):
    M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real; k = kern(v, T)/nv
    tm = terms(v, T)/nv; room = (np.conj(v) @ M @ v).real/nv
    R = lp @ k; G = (P/gp/np.sqrt(P)) @ k; F = Mz(T)*G
    rows.append([R, G, F.real, abs(F), room])
X = np.array(rows); room = X[:, 4]
print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, red primes {lo}..{hi} ({len(P)} primes); gap factor (log p)/g_p: mean {np.mean(lp/gp):.2f}, sd {np.std(lp/gp):.2f}, max {np.max(lp/gp):.2f}")
for name, j in (("plain red shell R", 0), ("primes/gaps x weight, G", 1), ("x inverse Euler product, Re F", 2), ("|F|", 3)):
    c = X[:, j]; print(f"  {name:31s} swing/size {c.std()/math.sqrt(np.mean(c**2)):.2f}   corr. with R {np.corrcoef(c, X[:,0])[0,1]:+.2f}   corr. with the room {np.corrcoef(c, room)[0,1]:+.2f}")
