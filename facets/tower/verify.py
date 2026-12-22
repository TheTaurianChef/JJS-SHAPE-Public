import mpmath as mp, json
mp.mp.dps=30
def th(t): return mp.jtheta(3,0,mp.e**(-mp.pi*t))
def Lam(s,k): return mp.quad(lambda t:(th(t)**k-1)*(t**(s-1)+t**(k/mp.mpf(2)-s-1)),[1,2,6,mp.inf])-1/s-1/(k/mp.mpf(2)-s)
def Zk(s,k): return Lam(s,k)/(mp.pi**-s*mp.gamma(s))     # = sum r_k(n) n^-s, O(1) size
d=json.load(open('towerzeros.json'))
for k in ('3','4'):
    print('floor',k)
    for (x,y) in d[k]['off']:
        try: z=mp.findroot(lambda s: Zk(s,int(k)),mp.mpc(x,y),tol=1e-20)
        except Exception as e: print('  ',x,y,'no convergence'); continue
        nb=max(abs(Zk(z+dz,int(k))) for dz in (0.05,-0.05,0.05j,-0.05j))
        print(f'   start {x:.4f}+{y:.4f}i -> {mp.nstr(z,12)}  |Z| there {mp.nstr(abs(Zk(z,int(k))),3)}  vs nearby {mp.nstr(nb,3)}')
