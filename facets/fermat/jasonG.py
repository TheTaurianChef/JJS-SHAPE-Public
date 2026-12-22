import mpmath as mp, json
exec(open('jasonF.py').read().split("out = {}")[0])
mp.mp.dps = 40
c = 2*mp.pi**2 - 1j
def G(s): return F_cont(s, K=30, Pc=300)*C0/c + 1        # F_cont divides by (2pi-1); undo, then Jason's 2pi^2 - i
rows = []
for n in (1, 2, 3, 4, 5):
    rho = mp.zetazero(n); s0 = 1 - rho/9; u0 = rho
    # rest of F at rho (everything but the k=1 log zeta), then u - rho ~ exp(-c - A)/zeta'(rho)
    A = mp.fsum(mp.mpf(mu(k))/k*mp.log(mp.zeta(k*u0)) for k in range(2, 30) if mu(k)) + \
        mp.fsum(mp.power(p**3 + 1, 3*(s0 - 1)) - mp.power(p, -9*(1 - s0)) for p in PR if p <= 300)
    du = mp.exp(-c - A)/mp.zeta(u0, derivative=1); s_guess = 1 - (u0 + du)/9
    try:
        sz = mp.findroot(G, s_guess, tol=1e-30)
    except Exception as e:
        sz = s_guess
    d = sz - s0
    rows.append(dict(n=n, gamma=float(rho.imag), s0=[float(s0.real), float(s0.imag)], zero=[float(sz.real), float(sz.imag)],
                     distance=float(abs(d)), beta_equiv=float(1 - 9*(sz.real - 0) + 0) if False else float(9*(1 - sz.real)), G_at_zero=float(abs(G(sz)))))
    print(f"zeta zero {n} (height {float(rho.imag):.3f}): G's zero at s = {mp.nstr(sz.real,14)} {mp.nstr(sz.imag,14)}i, "
          f"distance from 1 - rho/9: {mp.nstr(abs(d),3)} | as a beta: {mp.nstr(9*(1 - sz.real),12)} | |G| there {mp.nstr(abs(G(sz)),3)}", flush=True)
json.dump(rows, open('jasonG.json', 'w'), indent=1)
