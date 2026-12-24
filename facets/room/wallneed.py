import numpy as np, json, sys
from sympy import primerange
Z=np.load('facets/halo/zeta_zeros_20000.npy'); PR=list(primerange(2,30000))[:3000]
out={}
for T in [100,300,1000,3000,6000,10000,15000]:
    a,b=T,T+60; z=Z[(Z>a+1)&(Z<b-1)]
    E=np.arange(a-1,b+1,0.001); lg=np.log(E/(2*np.pi))
    th=E/2*lg-E/2-np.pi/8+1/(48*E); ph=np.zeros_like(E); gap=2*np.pi/np.log(z/(2*np.pi))
    ok=[]
    for n,p in enumerate(PR,1):
        ph+=-np.angle(1-p**-0.5*np.exp(-1j*E*np.log(p)))
        G=(th+ph)/np.pi+1.5; k=np.floor(G); i=np.where(k[1:]!=k[:-1])[0]
        lev=E[i]; lev=lev[(lev>a+1)&(lev<b-1)]
        good=len(lev)==len(z) and np.all(np.abs(lev-z)<0.25*gap) if len(lev)==len(z) else False
        ok.append(bool(good))
    ok=np.array(ok); bad=np.where(~ok)[0]
    need=int(bad[-1]+2) if len(bad) else 1
    if need>len(PR): need=None
    first=int(np.argmax(ok)+1) if ok.any() else None
    out[T]=dict(zeros=len(z),first_ok=first,stays_ok_from=need,prime_at=PR[need-1] if need else None)
    print(T,out[T],flush=True)
json.dump(out,open('facets/room/wallneed.json','w'),indent=1)
