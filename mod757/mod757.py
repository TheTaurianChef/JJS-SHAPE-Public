"""Counting the primes by 757.
 1. Prime race: primes up to X in the 756 classes a mod 757 (a != 0). Spread of the counts against the even share
    pi(X)/756 and against the square-root scale expected under GRH.
 2. Large-values test twisted by a Dirichlet character chi mod 757 (generator g, chi(g^k) = e^{2 pi i j k / 756}):
    D_chi(t) = sum Lambda(n) chi(n) n^{-1/2-it} w(log n/log N), compared with the same weights and random signs.
    j = 378 gives the real (quadratic) character, the Legendre symbol mod 757; j = 1 a complex character of order 756.
Usage: python3 mod757.py"""
import numpy as np, math
q = 757; X = 10**7
sv = np.ones(X + 1, bool); sv[:2] = False
for p in range(2, int(X**.5) + 1):
    if sv[p]: sv[p*p::p] = False
ps = np.nonzero(sv)[0]
cnt = np.bincount(ps % q, minlength=q)[1:]; mean = len(ps[ps != q])/(q - 1)
print(f"1. primes up to {X:,}: {len(ps):,}; per class mean {mean:.1f}, min {cnt.min()} max {cnt.max()}, sd {cnt.std():.1f}; sqrt(mean) {math.sqrt(mean):.1f}")
qr = set(pow(a, 2, q) for a in range(1, q)); r = np.array([a in qr for a in range(1, q)])
print(f"   quadratic residues vs non-residues: mean count {cnt[r].mean():.1f} vs {cnt[~r].mean():.1f} (Chebyshev's bias favours non-residues)")
# primitive root and discrete log
def is_gen(g):
    m = q - 1; f = [2, 3, 7]   # 756 = 2^2 * 3^3 * 7
    return all(pow(g, m//d, q) != 1 for d in f)
g = next(x for x in range(2, q) if is_gen(x)); dlog = np.zeros(q, int); v = 1
for k in range(q - 1): dlog[v] = k; v = v*g % q
print(f"   primitive root mod 757: {g}")
def lvtest(T0, ex, j, S=8000, seed=1):
    rng = np.random.default_rng(seed); N = int(T0**ex)
    s2 = np.ones(N + 1, bool); s2[:2] = False
    for p in range(2, int(N**.5) + 1):
        if s2[p]: s2[p*p::p] = False
    pp = np.nonzero(s2)[0]; n, lam = [], []
    for p in pp:
        if p == q: continue
        x = int(p)
        while x <= N: n.append(x); lam.append(math.log(p)); x *= int(p)
    n = np.array(n); lam = np.array(lam); chi = np.exp(2j*math.pi*j*dlog[n % q]/(q - 1))
    a = lam/np.sqrt(n)*np.cos(np.pi*np.log(n)/(2*math.log(N)))**2*chi; ln = np.log(n.astype(float))
    t = rng.uniform(T0, 2*T0, S); sg = rng.choice([-1., 1.], len(a)); Dp = np.zeros(S, complex); Dr = np.zeros(S, complex)
    for i in range(0, S, 400):
        E = np.exp(-1j*np.outer(t[i:i+400], ln)); Dp[i:i+400] = E @ a; Dr[i:i+400] = E @ (a*sg)
    f = lambda D: (np.abs(D)**2/np.mean(np.abs(D)**2) > 4).mean()
    return f(Dp), f(Dr), len(a)
print("2. large-values test twisted by chi mod 757 (share of heights with |D|^2 > 4 x mean; prime sums vs random signs)")
for j, name in ((378, "Legendre symbol (real)"), (1, "order-756 character")):
    for T0, ex in ((1000, 1), (1000, 2)):
        res = [lvtest(T0, ex, j, seed=s) for s in (1, 2, 3)]
        pr = np.mean([x[0] for x in res]); rd = np.mean([x[1] for x in res])
        print(f"   {name:24s} T0={T0} length T^{ex}: primes {pr:.4f}  random {rd:.4f}  ratio {rd/max(pr,1e-9):.1f}  ({res[0][2]} terms)")
