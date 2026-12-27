import numpy as np, json, time
from sympy import isprime
def nu(p):
    x=np.arange(p); v=(x[:,None]**3+2*x[None,:]**3)%p
    return np.sum((v!=0)&((v+2)%p!=0))
P=[p for p in range(2,500) if isprime(p)]
S=float(np.prod([nu(p)/p**2/(1-1/p)**2 for p in P]))
small=[p for p in P if p<60]
res={'S':S}; t0=time.time()
for k in [6,7,8,9,10]:
    N=10**k; X=int(round(N**(1/3)))+1; cnt=0; fc=0.0; plain=0
    for y in range(1,int((N/2)**(1/3))+2):
        x=np.arange(1,X+1,dtype=np.int64); n=x**3+2*y**3; n=n[n+2<=N]
        if len(n)==0: continue
        fc+=float(np.sum(S/np.log(n)**2))
        ok=np.ones(len(n),bool)
        for p in small: ok&=((n%p!=0)|(n==p))&(((n+2)%p!=0)|(n+2==p))
        for v in n[ok]:
            v=int(v)
            if isprime(v) and isprime(v+2): cnt+=1
    for y in range(1,int(N**(1/3))+2):
        x=np.arange(1,X+1,dtype=np.int64); m=x**3+y**3; m=m[m+2<=N]
        for v in m[m<1000]:
            if isprime(int(v)) and isprime(int(v)+2): plain+=1
    res[k]=dict(cubic_twins=cnt,forecast=fc,ratio=cnt/fc if fc else None,plain_cube_twins=plain)
    print(k,res[k],'%.0fs'%(time.time()-t0),flush=True)
json.dump(res,open('experiments/cubictwins.json','w'),indent=1)
