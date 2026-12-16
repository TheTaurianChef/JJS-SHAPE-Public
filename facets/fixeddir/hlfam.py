"""Assume Hardy-Littlewood: does the family's mean-value bound close? (2026-12-16, Jason Viera Sr.: "Yes" to
"assume Hardy-Littlewood, plug it into your bound, and see if it closes").
For each fixed direction, the prime pressure over a smooth (Fejer, triangle) window of heights [T_lo, T_hi] is
p(T) = sum_n c_n e^(i f_n T), f = +-log n, and its windowed mean square is exactly
  E|p|^2 = sum_{m,n} c_m conj(c_n) w^(f_m - f_n),   w^(D) = e^(i D Tc) sinc^2(D H / 4).
Three versions, all divided by rho^2 (rho = minimum non-prime room, as fixeddir.py):
  MV     unconditional Montgomery-Vaughan (worst-case crowding), the bound used so far
  actual exact with the real primes up to the reach (what the truth gives; a 2nd moment can do no better)
  HL     diagonal (real prime powers) + off-diagonal prime pairs replaced by the Hardy-Littlewood prediction
         sum_{h even} S(h) Int c(x) conj c(x+h) w^(log(x/(x+h))) dx / log^2 x
Union over the family (Chebyshev): share <= sum_j E|p_j/rho_j|^2. Score = heard (unseen heights) - share.
Usage: python3 hlfam.py T_lo T_hi spacing heights   (REACHF env)"""
import sys, os, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp, NH = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
sys.argv = [sys.argv[0], str(Tlo), str(Thi), str(sp), str(NH)]
import fixeddir as F
K0 = F.K0; H = Thi - Tlo; Tc = (Tlo + Thi) / 2; X = math.exp(F.reach)
rng = np.random.default_rng(1)
idx = rng.permutation(NH); tr, te = np.sort(idx[: NH // 2]), np.sort(idx[NH // 2:])
nrm = lambda v: v / math.sqrt((np.conj(v) @ K0 @ v).real)
qf = lambda v, M: (np.conj(v) @ M @ v).real / (np.conj(v) @ K0 @ v).real
vs = [nrm(la.eigh(M, K0)[1][:, 0]) for M in F.M0]
what = lambda D: np.exp(1j * D * Tc) * np.sinc(D * H / (4 * math.pi)) ** 2       # np.sinc(x) = sin(pi x)/(pi x)
f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]
dd = np.full(len(fs), np.inf); dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
Wmv = np.empty(len(f)); Wmv[o] = 1 + 3 * math.pi / (H * dd)
Wexact = what(f[:, None] - f[None, :])
# Hardy-Littlewood singular series S(h) for even h
C2 = 0.6601618158468696; HMAX = 4000
S = np.zeros(HMAX + 1)
for h in range(2, HMAX + 1, 2):
    m, s = h, 2 * C2
    while m % 2 == 0: m //= 2
    p = 3
    while p * p <= m:
        if m % p == 0:
            s *= (p - 1) / (p - 2)
            while m % p == 0: m //= p
        p += 2
    if m > 1: s *= (m - 1) / (m - 2)
    S[h] = s
lx = np.linspace(math.log(2), F.reach, 1500); xs = np.exp(lx); dlx = lx[1] - lx[0]
hs = np.arange(2, HMAX + 1, 2)


def amp(v, L, sign):
    """a(L) = v* kap(+-L - D) v / v* K0 v at continuous log-frequencies L."""
    Kd = F.kap(sign * L[None, None, :] - F.D[:, :, None])
    return np.einsum('k,kln,l->n', np.conj(v), Kd, v) / (np.conj(v) @ K0 @ v).real


def moments(v):
    nv = (np.conj(v) @ K0 @ v).real
    r = np.array([qf(v, M) for M in F.M0]); p = np.array([qf(v, P) for P in F.Ps]); rho = (r - p).min()
    an = np.einsum('k,kln,l->n', np.conj(v), F.A, v) / nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v) / nv
    c = np.concatenate([F.WT * an, F.WT * bn]) / rho
    mv = float(np.sum(Wmv * np.abs(c) ** 2))
    actual = float(np.real(np.conj(c) @ Wexact @ c))
    diag = float(np.sum(np.abs(c) ** 2))
    off = 0.0
    for sign in (1, -1):
        cx = lambda L: np.log(np.exp(L)) / np.exp(L / 2) * amp(v, L, sign) / rho      # log x / sqrt x * a
        c1 = cx(lx)
        for h in hs[hs < X]:
            ok = xs + h <= X
            if not ok.any(): break
            x = xs[ok]; L2 = np.log(x + h)
            c2 = cx(L2); D = sign * (lx[ok] - L2)            # f_p - f_q for p = x, q = x + h
            integrand = c1[ok] * np.conj(c2) * what(D) * x / lx[ok] ** 2      # dx = x dlx; density 1/log^2 x
            off += 2 * S[h] * float(np.real(np.sum(integrand) * dlx))
    return mv, actual, diag + off, diag


print(f"T in [{Tlo:g},{Thi:g}], spacing {sp}, n = {F.n}, reach {F.reach:.2f} (primes to {X:.0f}); "
      f"family share = sum over members of E|p/rho|^2", flush=True)
print(f"  {'k':>3} {'MV':>7} {'actual':>7} {'HL':>7} {'diag':>7}   heard .1/.2/.3     score .2/.3: MV | actual | HL", flush=True)
out = []


def kmeans(V, k, iters=60):
    C = [V[j] for j in rng.choice(len(V), k, replace=False)]
    for _ in range(iters):
        lab = np.array([[abs(np.conj(c) @ K0 @ v) ** 2 for c in C] for v in V]).argmax(1); newC = []
        for j in range(k):
            Sj = [V[i] for i in range(len(V)) if lab[i] == j]
            if not Sj:
                newC.append(V[rng.integers(len(V))]); continue
            Pr = sum(np.outer(v, np.conj(v)) for v in Sj) / len(Sj)
            newC.append(nrm(la.eigh(K0 @ Pr @ K0, K0)[1][:, -1]))
        C = newC
    return C


for k in (1, 4, 16, 32):  # 2026-12-16 run stopped after T 2500-3000 k = 16 (slow HL integral; pattern clear)
    fam = kmeans([vs[i] for i in tr], k)
    m = np.array([moments(v) for v in fam]); tot = m.sum(0)
    heard = [float(np.mean([min(qf(v, F.Md[d][i]) for v in fam) < 0 for i in te])) for d in (0.1, 0.2, 0.3)]
    sc = lambda b: f"{heard[1] - b:+.2f}/{heard[2] - b:+.2f}"
    print(f"  {k:3d} {tot[0]:7.3f} {tot[1]:7.3f} {tot[2]:7.3f} {tot[3]:7.3f}   {heard[0]:.2f}/{heard[1]:.2f}/{heard[2]:.2f}"
          f"     {sc(tot[0])} | {sc(tot[1])} | {sc(tot[2])}", flush=True)
    out.append(dict(k=k, mv=tot[0], actual=tot[1], hl=tot[2], diag=tot[3], heard=heard,
                    per_member=m.tolist()))
json.dump(out, open(f'hlfam_{int(Tlo)}_{int(Thi)}_sp{sp}.json', 'w'), indent=1)
