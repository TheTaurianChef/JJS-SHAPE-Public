# How fast do the pinned zeros converge to zeta's? (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, math, json, time
exec(open('ground.py').read().split("out = {}")[0])
Z10=zside.Z[:10]; out=[]
Ps=[13,23,37,53,79,97,131,173,227,307,401,503,701,1009]
t0=time.time()
for P in Ps:
    m=64
    x,w,c,ev,_,_=ground(P,m)
    zz,_=zeros_of(x,w,c,tmax=52)
    err=[float(np.min(np.abs(zz-z))) for z in Z10]
    n_on=int(np.sum((zz>0.5)&(zz<52)))
    out.append(dict(P=P,lam0=float(ev[0]),lam1=float(ev[1]),err=err,n=n_on))
    print(f'P={P:5d} ({time.time()-t0:4.0f}s) ground {ev[0]:.2e} next {ev[1]:.2e} | errors for zeta zeros 1..10: '+' '.join(f'{e:.1e}' for e in err),flush=True)
json.dump(out,open('converge.json','w'),indent=1)
