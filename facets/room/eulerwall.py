import numpy as np, json
from sympy import primerange
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>12)&(Z<1000)]
E=np.arange(11.0,1001.0,0.0005)
th=E/2*np.log(E/(2*np.pi))-E/2-np.pi/8+1/(48*E)+7/(5760*E**3)
res={}
for P in [0,2,3,5,7,11,30,100,1000]:
    ph=np.zeros_like(E)
    for p in primerange(2,P+1):
        for c in range(0,len(E),400000):
            s=E[c:c+400000]; w=p**-0.5*np.exp(-1j*s*np.log(p))
            ph[c:c+400000]+= -np.angle(1-w)        # arg of (1-p^-s)^-1, continuous since |w|<1
    G=(th+ph)/np.pi+1.5
    k=np.floor(G); idx=np.where(k[1:]!=k[:-1])[0]
    lev=E[idx]+(E[idx+1]-E[idx])*((np.maximum(k[idx],k[idx+1]))-G[idx])/(G[idx+1]-G[idx])
    gap=2*np.pi/np.log(Z/(2*np.pi))
    d=np.array([np.min(np.abs(lev-z)) for z in Z])/gap
    # one-to-one: each level used once
    r=dict(levels=int(len(lev)),zeros=int(len(Z)),within10=round(float(np.mean(d<0.1)),3),within25=round(float(np.mean(d<0.25)),3),
           median=round(float(np.median(d)),3))
    res[P]=r; print(P,r,flush=True)
json.dump(res,open('facets/room/eulerwall.json','w'),indent=1)
