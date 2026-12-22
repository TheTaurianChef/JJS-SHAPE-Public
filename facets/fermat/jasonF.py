import mpmath as mp, numpy as np, math, json
mp.mp.dps = 20
PR = [int(p) for p in mp.matrix([0])] if False else None
sv = np.ones(200001, bool); sv[:2] = False
for i in range(2, 448):
    if sv[i]: sv[i*i::i] = False
PR = np.nonzero(sv)[0].tolist(); C0 = 2*mp.pi - 1
def mu(k):
    r, n, p = 1, k, 2
    while p*p <= n:
        if n % p == 0:
            n //= p
            if n % p == 0: return 0
            r = -r
        p += 1
    return -r if n > 1 else r
def F_raw(s, N=200000):                                     # the literal prime sum (converges for Re s < 8/9)
    return mp.fsum(mp.power(p**3 + 1, 3*(s - 1)) for p in PR if p <= N)/C0
def F_cont(s, K=40, Pc=2000):                               # continuation: P(9(1-s)) via log zeta, + correction
    u = 9*(1 - s); P = mp.fsum(mp.mpf(mu(k))/k*mp.log(mp.zeta(k*u)) for k in range(1, K) if mu(k))
    corr = mp.fsum(mp.power(p**3 + 1, 3*(s - 1)) - mp.power(p, -u) for p in PR if p <= Pc)
    return (P + corr)/C0
out = {}
s = mp.mpf('0.4') + 0.3j
print("check (Re s = 0.4): raw prime sum", mp.nstr(F_raw(s), 10), "| continuation", mp.nstr(F_cont(s), 10))
out['check'] = [str(F_raw(s)), str(F_cont(s))]
def winding_logzeta(center_u, r=0.02, n=400):              # jump of log zeta around a u-loop / 2 pi i  (= zeros inside)
    tot = 0; prev = mp.zeta(center_u + r)
    for j in range(1, n + 1):
        cur = mp.zeta(center_u + r*mp.expj(2*mp.pi*j/n)); tot += mp.im(mp.log(cur/prev)); prev = cur
    return tot/(2*mp.pi)
zs = [mp.zetazero(k) for k in (1, 2, 3, 4, 5)]
print("\nsmall loops around s = 1 - rho/9 (zeros of zeta) and at the off-line spots beta = 0.6, 0.75 (same heights):")
rows = []
for z in zs:
    g = z.imag
    for beta in (0.5, 0.6, 0.75):
        u0 = mp.mpf(beta) + 1j*g; s0 = 1 - u0/9
        wnum = winding_logzeta(u0)                         # F's jump around s0, in units of 2 pi i/(2pi-1)  (orientation flips with u = 9(1-s))
        rows.append(dict(gamma=float(g), beta=beta, s_re=float(s0.real), s_im=float(s0.imag), winding=float(wnum)))
        print(f"  zero height {float(g):7.3f}, beta {beta}: loop at s = {float(s0.real):.4f}{float(s0.imag):+.4f}i -> whole number {float(wnum):+.4f}")
out['loops'] = rows
def rect_count(b0, b1, t0, t1, n=4000):                    # zeros of zeta in the rectangle b0<Re<b1, t0<Im<t1 by argument principle
    pts = []
    for j in range(n): pts.append(mp.mpc(b0 + (b1 - b0)*j/n, t0))
    for j in range(n): pts.append(mp.mpc(b1, t0 + (t1 - t0)*j/n))
    for j in range(n): pts.append(mp.mpc(b1 - (b1 - b0)*j/n, t1))
    for j in range(n): pts.append(mp.mpc(b0, t1 - (t1 - t0)*j/n))
    pts.append(pts[0]); tot = 0; prev = mp.zeta(pts[0])
    for q in pts[1:]:
        cur = mp.zeta(q); tot += mp.im(mp.log(cur/prev)); prev = cur
    return tot/(2*mp.pi)
a = rect_count(0.2, 0.8, 10, 100); b = rect_count(0.51, 0.95, 10, 100)
print(f"\nbig loops (heights 10-100): around the whole strip 0.2<beta<0.8: {float(a):.4f} zeros (known: 29) | right of the line 0.51<beta<0.95: {float(b):.4f}")
out['rect_strip'] = float(a); out['rect_right'] = float(b)
json.dump(out, open('jasonF.json', 'w'), indent=1)
