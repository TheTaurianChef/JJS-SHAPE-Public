import mpmath as mp
exec(open('jasonG.py').read().split("rows = []")[0])
mp.mp.dps = 60
for sq in (1, 2, 3):
    cc = c*sq; rho = mp.zetazero(1); s0 = 1 - rho/9
    A = mp.fsum(mp.mpf(mu(k))/k*mp.log(mp.zeta(k*rho)) for k in range(2, 30) if mu(k)) + \
        mp.fsum(mp.power(p**3 + 1, 3*(s0 - 1)) - mp.power(p, -9*(1 - s0)) for p in PR if p <= 300)
    du = mp.exp(-cc - A)/mp.zeta(rho, derivative=1); sz = 1 - (rho + du)/9
    Gs = lambda s: F_cont(s, K=30, Pc=300)*C0/cc + 1
    print(f"sqrt(x) = {sq}: G's zero sits {mp.nstr(abs(sz - s0), 3)} from zeta's first zero (beta {mp.nstr(9*(1 - sz.real), 25)}), |G| there {mp.nstr(abs(Gs(sz)), 3)}")
