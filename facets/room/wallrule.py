import numpy as np, json
from sympy import primerange, isprime
Z=np.load('facets/halo/zeta_zeros_20000.npy'); PR=list(primerange(2,5000))[:400]
def first(a,tol,cap=400):
    b=a+60; z=Z[(Z>a+1)&(Z<b-1)]; E=np.arange(a-1,b+1,0.001)
    th=E/2*np.log(E/(2*np.pi))-E/2-np.pi/8+1/(48*E); ph=np.zeros_like(E); gap=2*np.pi/np.log(z/(2*np.pi))
    for n,p in enumerate(PR[:cap],1):
        ph+=-np.angle(1-p**-0.5*np.exp(-1j*E*np.log(p)))
        G=(th+ph)/np.pi+1.5; k=np.floor(G); i=np.where(k[1:]!=k[:-1])[0]; lev=E[i]; lev=lev[(lev>a+1)&(lev<b-1)]
        if len(lev)==len(z) and np.all(np.abs(lev-z)<tol*gap): return n
    return None
Ts=np.round(np.geomspace(50,17500,30)).astype(int); rows=[]
for T in Ts:
    for off in (0,60,120):
        rows.append(dict(T=int(T+off),n25=first(T+off,0.25),n15=first(T+off,0.15)))
    print(rows[-3:],flush=True)
json.dump(rows,open('facets/room/wallrule.json','w'))
