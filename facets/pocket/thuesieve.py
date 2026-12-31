"""Congruence sieve: can (p-g1) p (p+g2) + 1 = 2^a 3^b with p-g1, p, p+g2 all prime > 3? See notes 31 Dec."""
import numpy as np, json, sys
from sympy import primerange, n_order
def run(g1,g2,L2,L3,qmax=400000):
    ok3=[x for x in range(3) if x%3 and (x-g1)%3 and (x+g2)%3 and ((x-g1)*x*(x+g2)+1)%3==0]
    if not ok3: return True,["mod 3"],0
    allowed=np.ones((L2,L3),bool); used=[]
    for q in primerange(5,qmax):
        o2,o3=n_order(2,q),n_order(3,q)
        if L2%o2 or L3%o3: continue
        x=np.arange(q,dtype=np.int64)
        ok=(x!=0)&((x-g1)%q!=0)&((x+g2)%q!=0)
        vals=np.unique(((((x-g1)%q)*x%q)*((x+g2)%q)%q+1)[ok]%q)
        p2=np.array([pow(2,a,q) for a in range(o2)],dtype=np.int64); p3=np.array([pow(3,b,q) for b in range(o3)],dtype=np.int64)
        hit=np.isin((p2[:,None]*p3[None,:])%q,vals)
        if hit.all(): continue
        allowed&=np.tile(hit,(L2//o2,L3//o3)); used.append(q)
        if not allowed.any(): return True,used,0
    return False,used,int(allowed.sum())
out={}
pairs=[(g1,g2) for g1 in range(2,13,2) for g2 in range(2,13,2)]
for L2,L3 in [(720,720),(5040,5040),(10080,10080),(20160,10080),(10080,20160)]:
    for g1,g2 in pairs:
        k=f"{g1},{g2}"
        if out.get(k,{}).get("proved"): continue
        ok,used,left=run(g1,g2,L2,L3)
        out[k]=dict(proved=ok,L2=L2,L3=L3,moduli_used=len(used),classes_left=left,how=("mod 3" if used==["mod 3"] else "sieve"))
    print(L2,L3,"proved",sum(v["proved"] for v in out.values()),"of",len(out),"left:",[k for k,v in out.items() if not v["proved"]],flush=True)
    json.dump(out,open("experiments/thuesieve.json","w"),indent=1)
