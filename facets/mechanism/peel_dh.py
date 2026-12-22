import mpmath as mp, numpy as np, json, time
mp.mp.dps=20
chi=[0,1,1j,-1j,-1]; chib=[0,1,-1j,1j,-1]
def Lam(s,c): return (5/mp.pi)**((s+1)/2)*mp.gamma((s+1)/2)*mp.dirichlet(s,c)
s0=mp.mpc(0.3,2.1); W=Lam(s0,chi)/Lam(1-s0,chib); phi=mp.arg(W)/2
print('root number W =',mp.nstr(W,12),' |W| =',mp.nstr(abs(W),12))
def Z(s,c,ph): return mp.e**(-1j*ph)*Lam(s,c)
def F(s,a): return a*Z(s,chi,phi)+(1-a)*Z(s,chib,-phi)
T=np.arange(0.5,130.0,0.05); t0=time.time()
Z1=np.array([complex(Z(mp.mpc(0.5,t),chi,phi)) for t in T]); Z2=np.array([complex(Z(mp.mpc(0.5,t),chib,-phi)) for t in T])
print('max imag part on the line (should be ~0):',np.abs(Z1.imag).max()/np.abs(Z1).max(),np.abs(Z2.imag).max()/np.abs(Z2).max(),f'({time.time()-t0:.0f}s)')
# zeros counted by the argument principle: total in the strip up to T (Riemann-von Mangoldt for conductor 5)
def Ntot(t): return t/(2*mp.pi)*mp.log(5*t/(2*mp.pi*mp.e))
res={}
for a in (1.0,0.9,0.8,0.7,0.6,0.5):
    f=a*Z1.real+(1-a)*Z2.real
    on=np.nonzero(np.sign(f[:-1])*np.sign(f[1:])<0)[0]
    res[a]=dict(on_line_to_130=int(len(on)),on_to_60=int(np.sum(T[on]<60)),on_to_100=int(np.sum(T[on]<100)))
    print(f'a={a:.1f}: zeros ON the line up to 60 / 100 / 130: {res[a]["on_to_60"]} / {res[a]["on_to_100"]} / {res[a]["on_line_to_130"]}   (expected total about {float(Ntot(60)):.1f} / {float(Ntot(100)):.1f} / {float(Ntot(130)):.1f})',flush=True)
# off-line zero of Davenport-Heilbronn (a=1/2)
z=mp.findroot(lambda s: F(s,0.5), mp.mpc(0.808,85.70))
print('off-line zero at a=1/2:',mp.nstr(z,10),' |F| there',mp.nstr(abs(F(z,0.5)),3))
# follow it as a slides toward 1
path=[(0.5,float(z.real),float(z.imag))]; a=0.5
while a<0.999:
    a=round(a+0.01,3)
    try:
        z=mp.findroot(lambda s: F(s,a), z)
    except Exception as e:
        print('lost track at a=',a,e); break
    path.append((a,float(z.real),float(z.imag)))
    if abs(z.real-0.5)<1e-8: print(f'pair lands on the line at a ~ {a}: t = {float(z.imag):.4f}'); break
for p in path[::5]: print('  a=%.2f  zero at %.6f + %.4f i'%p)
json.dump(dict(W=str(W),counts={str(k):v for k,v in res.items()},dh_zero=str(path[0]),path=path),open('peel_dh.json','w'),indent=1)
