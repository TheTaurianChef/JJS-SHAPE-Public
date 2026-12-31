import json, numpy as np
from sage.all__sagemath_schemes import EllipticCurve, ZZ
from sympy import primerange, n_order
res={}
for g1,g2 in [(12,4),(12,12)]:
    A=g2-g1; B=-g1*g2; d=3
    E=EllipticCurve([0,d*A,0,d*d*B,d**3]); r={}
    try:
        E.two_descent(second_limit=13); r["rank_after_2descent"]=int(E.rank(proof=True)); pts=E.integral_points()
        sols=[]
        for P in pts:
            X=ZZ(P[0])
            if X%3==0:
                x=X//3; fx=x**3+A*x**2+B*x+1
                n=abs(fx)
                while n and n%2==0: n//=2
                while n and n%3==0: n//=3
                if fx>0 and n==1: sols.append([int(x),int(fx)])
        r["integral_points"]=len(pts); r["sols"]=sols
    except Exception as e:
        r["descent_error"]=str(e)[:150]
        try: r["rank_analytic"]=int(E.analytic_rank())
        except Exception as e2: r["analytic_error"]=str(e2)[:100]
    # targeted sieve: only the d = 3 classes (a even, b odd)
    L2,L3=5040,5040
    allowed=np.zeros((L2,L3),bool); allowed[0::2,1::2]=True
    for q in primerange(5,400000):
        o2,o3=n_order(2,q),n_order(3,q)
        if L2%o2 or L3%o3: continue
        x=np.arange(q,dtype=np.int64); ok=(x!=0)&((x-g1)%q!=0)&((x+g2)%q!=0)
        vals=np.unique(((((x-g1)%q)*x%q)*((x+g2)%q)%q+1)[ok]%q)
        p2=np.array([pow(2,a,q) for a in range(o2)]); p3=np.array([pow(3,b,q) for b in range(o3)])
        hit=np.isin((p2[:,None]*p3[None,:])%q,vals)
        if hit.all(): continue
        allowed&=np.tile(hit,(L2//o2,L3//o3))
        if not allowed.any(): break
    r["sieve_d3_classes_left"]=int(allowed.sum())
    res[f"{g1},{g2}"]=r; print(g1,g2,r,flush=True)
json.dump(res,open("experiments/ecfix.json","w"),indent=1)
