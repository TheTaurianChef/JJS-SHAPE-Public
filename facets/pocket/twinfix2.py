import numpy as np, json
from sympy import primerange, n_order
from sage.all__sagemath_schemes import EllipticCurve
def sieve_class(g1,g2,amod,bmod,L2,L3,qmax):
    allowed=np.zeros((L2,L3),bool); allowed[amod::2,bmod::2]=True
    for q in primerange(5,qmax):
        o2,o3=n_order(2,q),n_order(3,q)
        if L2%o2 or L3%o3: continue
        x=np.arange(q,dtype=np.int64); ok=(x!=0)&((x-g1)%q!=0)&((x+g2)%q!=0)
        vals=np.unique(((((x-g1)%q)*x%q)*((x+g2)%q)%q+1)[ok]%q)
        p2=np.array([pow(2,a,q) for a in range(o2)]); p3=np.array([pow(3,b,q) for b in range(o3)])
        hit=np.isin((p2[:,None]*p3[None,:])%q,vals)
        if hit.all(): continue
        allowed&=np.tile(hit,(L2//o2,L3//o3))
        if not allowed.any(): return 0
    return int(allowed.sum())
out={}
for (g1,g2,d,am,bm) in [(94,2,3,0,1),(100,2,6,1,1)]:
    A=g2-g1;B=-g1*g2; E=EllipticCurve([0,d*A,0,d*d*B,d**3])
    r={"analytic_rank":int(E.analytic_rank()),"root_number":int(E.root_number())}
    for L2,L3 in [(10080,10080),(20160,10080),(10080,20160),(27720,13860)]:
        left=sieve_class(g1,g2,am,bm,L2,L3,2000000)
        r[f"sieve_{L2}x{L3}"]=left
        if left==0: break
    out[f"{g1},{g2},d{d}"]=r; print(g1,g2,d,r,flush=True)
json.dump(out,open("experiments/twinfix2.json","w"),indent=1)
