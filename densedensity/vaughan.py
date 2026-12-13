"""Vaughan's identity on the red shells (n from sqrt T to T^0.9). For n > U:
  Lambda(n) = a1(n) + a2(n) + a3(n),  a1 = sum_{bd=n, d<=V} mu(d) log b                     (type I)
                                       a2 = -sum_{bcd=n, c<=U, d<=V} mu(d) Lambda(c)          (type I')
                                       a3 = -sum_{mk=n, m>V, k>U} Lambda(k) sum_{d|m, d<=V} mu(d)  (type II, bilinear)
Each piece is put along the closed-form weak direction v(T) with the facet's own kernel (all integers n, not only primes).
Reports per piece: mean and swing (sd over heights) against the average room, and the splitting loss
(sum of the pieces' swings / swing of the whole red shell): what bounding the pieces separately throws away.
Usage: python3 vaughan.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open('primealong.py').read().split("thetas = ")[0])
lo, hi = int(math.ceil(math.sqrt(Tlo))), int(Tlo**0.9)
N = hi; mu = np.ones(N + 1, int); lam = np.zeros(N + 1); isp = np.ones(N + 1, bool); isp[:2] = False
for p in range(2, N + 1):
    if isp[p]:
        isp[2*p::p] = False; mu[p::p] *= -1; mu[p*p::p*p] = 0; q = p
        while q <= N: lam[q] = math.log(p); q *= p
mu[0] = 0
nn = np.arange(lo, hi + 1); ln = np.log(nn.astype(float))
An = kap(ln[None, None, :] - D[:, :, None]); Bn = kap(-ln[None, None, :] - D[:, :, None])
def kern(v, T):   # contribution of a unit coefficient at n, along v (prime-part convention: -Re(...)/sqrt n)
    al = np.einsum('k,kln,l->n', np.conj(v), An, v); be = np.einsum('k,kln,l->n', np.conj(v), Bn, v)
    return -(np.exp(1j*T*ln)*al + np.exp(-1j*T*ln)*be).real/np.sqrt(nn)
for U in tuple(int(u) for u in __import__("os").environ.get("UV", "4,8,16").split(",")):
    V = U; a1 = np.zeros(N + 1); a2 = np.zeros(N + 1); a3 = np.zeros(N + 1)
    for d in range(1, V + 1):
        if mu[d]:
            for b in range(1, N//d + 1): a1[b*d] += mu[d]*math.log(b)
            for c in range(1, U + 1):
                if lam[c]:
                    for b in range(1, N//(c*d) + 1): a2[b*c*d] -= mu[d]*lam[c]
    s = np.zeros(N + 1)
    for d in range(1, V + 1):
        if mu[d]: s[d::d] += mu[d]
    for m in range(V + 1, N + 1):
        if s[m]:
            for k in range(U + 1, N//m + 1):
                if lam[k]: a3[m*k] -= lam[k]*s[m]
    chk = np.max(np.abs((a1 + a2 + a3 - lam)[lo:hi + 1]))
    rows = []
    for T in np.linspace(Tlo, Thi, NH):
        M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real; kv = kern(v, T)/nv
        tm = terms(v, T)/nv; p = tm.sum(); pi = (np.conj(v) @ M @ v).real/nv - p
        rows.append([kv @ lam[lo:hi+1], kv @ a1[lo:hi+1], kv @ a2[lo:hi+1], kv @ a3[lo:hi+1], pi + p])
    R = np.array(rows); room = R[:, 4].mean(); sd = R[:, :4].std(0)
    print(f"U = V = {U}: identity check max error {chk:.1e}; red shell n = {lo}..{hi}; average room {room:.3f}")
    for name, j in (("red shell (Lambda)", 0), ("type I", 1), ("type I'", 2), ("type II (bilinear)", 3)):
        print(f"   {name:20s} mean {R[:,j].mean():+8.3f}   swing {sd[j]:7.3f}   swing / room {sd[j]/room:7.1f}")
    print(f"   splitting loss (sum of piece swings / whole swing): {sd[1:].sum()/sd[0]:.1f}x")
