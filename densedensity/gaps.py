"""Use the gaps, not the primes: summation by parts on the red shells (n from sqrt T to T^0.9), along the weak direction.
 S = sum Lambda(n) k(n) = ramp + debt,  ramp = sum k(n) (primes spread evenly, no primes in it),
 debt = sum (Lambda(n) - 1) k(n) = psi/E boundary terms - sum E(n) (k(n+1) - k(n)),  E(n) = psi(n) - n (the debt in each gap)
Reports swings against the room, and two bounds on the debt that use no cancellation:
 with the true |E(n)|, and with Buthe's proved |psi(x) - x| <= 0.94 sqrt x (11 < x <= 1e19).
Usage: python3 gaps.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open('primealong.py').read().split("thetas = ")[0])
lo, hi = int(math.ceil(math.sqrt(Tlo))), int(Tlo**0.9)
lam = np.zeros(hi + 2); isp = np.ones(hi + 2, bool); isp[:2] = False
for p in range(2, hi + 2):
    if isp[p]:
        isp[2*p::p] = False; q = p
        while q <= hi + 1: lam[q] = math.log(p); q *= p
psi = np.cumsum(lam); Err = psi - np.arange(hi + 2)
nn = np.arange(lo, hi + 2); ln = np.log(nn.astype(float))
An = kap(ln[None, None, :] - D[:, :, None]); Bn = kap(-ln[None, None, :] - D[:, :, None])
def kern(v, T):
    al = np.einsum('k,kln,l->n', np.conj(v), An, v); be = np.einsum('k,kln,l->n', np.conj(v), Bn, v)
    return -(np.exp(1j*T*ln)*al + np.exp(-1j*T*ln)*be).real/np.sqrt(nn)
rows = []
for T in np.linspace(Tlo, Thi, NH):
    M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real; k = kern(v, T)/nv
    kk = k[:-1]; dk = np.diff(k)                                  # k(n) for n = lo..hi, and k(n+1) - k(n)
    S = lam[lo:hi+1] @ kk; ramp = kk.sum(); debt = S - ramp
    Ev = Err[lo:hi+1]; bnd = abs(Err[hi]*k[hi - lo]) + abs(Err[lo-1]*kk[0])
    b_true = bnd + np.sum(np.abs(Ev[:-1]*dk[:-1])); b_buthe = 0.94*(math.sqrt(hi)*abs(k[hi-lo]) + math.sqrt(lo-1)*abs(kk[0]) + np.sum(np.sqrt(np.arange(lo, hi))*np.abs(dk[:-1])))
    tm = terms(v, T)/nv; p = tm.sum(); pi = (np.conj(v) @ M @ v).real/nv - p
    rows.append([S, ramp, debt, b_true, b_buthe, pi + p])
R = np.array(rows); room = R[:, 5].mean()
print(f"T in [{Tlo:g},{Thi:g}], {NH} heights; red shell n = {lo}..{hi}; average room {room:.3f}")
for name, j in (("red shell (primes)", 0), ("ramp (no primes)", 1), ("debt in the gaps", 2)):
    print(f"  {name:22s} mean {R[:,j].mean():+8.3f}   swing {R[:,j].std():7.3f}   swing / room {R[:,j].std()/room:7.1f}")
print(f"  bound on the debt with no cancellation, true |E(n)|:      median {np.median(R[:,3]):9.2f}  = {np.median(R[:,3])/room:8.0f} x room")
print(f"  bound on the debt with no cancellation, Buthe 0.94 sqrt n: median {np.median(R[:,4]):9.2f}  = {np.median(R[:,4])/room:8.0f} x room")
