import json, time, sys, numpy as np
from sage.all__sagemath_schemes import EllipticCurve, ZZ, QQ, is_prime
from sympy import primerange, n_order
def mod3_impossible(g1,g2):
    return not any(x%3 and (x-g1)%3 and (x+g2)%3 and ((x-g1)*x*(x+g2)+1)%3==0 for x in range(3))
def smooth3(n):
    n=abs(n)
    if n==0: return False
    while n%2==0: n//=2
    while n%3==0: n//=3
    return n==1
QS=[q for q in primerange(5,400000)]
ORD={}
def sieve_class(g1,g2,amod,bmod,L2=5040,L3=5040):
    allowed=np.zeros((L2,L3),bool); allowed[amod::2,bmod::2]=True
    for q in QS:
        if q not in ORD: ORD[q]=(n_order(2,q),n_order(3,q))
        o2,o3=ORD[q]
        if L2%o2 or L3%o3: continue
        x=np.arange(q,dtype=np.int64); ok=(x!=0)&((x-g1)%q!=0)&((x+g2)%q!=0)
        vals=np.unique(((((x-g1)%q)*x%q)*((x+g2)%q)%q+1)[ok]%q)
        p2=np.array([pow(2,a,q) for a in range(o2)]); p3=np.array([pow(3,b,q) for b in range(o3)])
        hit=np.isin((p2[:,None]*p3[None,:])%q,vals)
        if hit.all(): continue
        allowed&=np.tile(hit,(L2//o2,L3//o3))
        if not allowed.any(): return True
    return False
pats=[(g,2) for g in range(2,121,2)]+[(2,g) for g in range(4,121,2)]
out={}; t0=time.time()
for g1,g2 in pats:
    k=f"{g1},{g2}"; row={}
    if mod3_impossible(g1,g2):
        row["how"]="mod 3"; row["proved"]=True; out[k]=row; continue
    A=g2-g1; B=-g1*g2; sols=[]; ok=True; how=[]
    for d,(am,bm) in zip((1,2,3,6),((0,0),(1,0),(0,1),(1,1))):
        E=EllipticCurve([0,d*A,0,d*d*B,d**3])
        try:
            E.rank(proof=True); pts=E.integral_points(); how.append(f"d{d}:curve")
        except Exception:
            try:
                E.rank(only_use_mwrank=False,proof=True)
                G=E.gens(only_use_mwrank=False,proof=True); pts=E.integral_points(mw_base=list(G)); how.append(f"d{d}:analytic")
            except Exception:
                if sieve_class(g1,g2,am,bm): how.append(f"d{d}:sieve"); continue
                ok=False; how.append(f"d{d}:OPEN"); continue
        for P in pts:
            X=ZZ(P[0])
            if X%d: continue
            x=X//d; fx=x**3+A*x**2+B*x+1
            if fx>0 and smooth3(fx): sols.append((int(x),int(fx)))
    real=[s for s in sols if s[1]%3==0 and s[0]>5 and is_prime(s[0]) and is_prime(s[0]-g1) and is_prime(s[0]+g2)]
    row.update(how=how, solutions=sorted(set(sols)), real=real, proved=ok and not real)
    out[k]=row
    print(k, "proved" if row["proved"] else "OPEN", how, sorted(set(sols))[:8], round(time.time()-t0),"s", flush=True)
    json.dump(out,open("experiments/twinrocket.json","w"),indent=1)
json.dump(out,open("experiments/twinrocket.json","w"),indent=1)
print("TOTAL proved", sum(v["proved"] for v in out.values()), "of", len(out))
