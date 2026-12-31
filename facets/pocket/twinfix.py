import json
from cypari2 import Pari
from sage.all__sagemath_schemes import EllipticCurve, ZZ, QQ
pari=Pari(); pari.allocatemem(2*10**9)
todo={(46,2):(3,6),(70,2):(3,6),(76,2):(3,),(82,2):(3,),(94,2):(3,),(100,2):(6,),(2,24):(3,)}
def smooth3(n):
    n=abs(n)
    if n==0: return False
    while n%2==0: n//=2
    while n%3==0: n//=3
    return n==1
out={}
for (g1,g2),ds in todo.items():
    A=g2-g1; B=-g1*g2; row={}
    for d in ds:
        E=EllipticCurve([0,d*A,0,d*d*B,d**3])
        e=pari.ellinit([0,d*A,0,d*d*B,d**3])
        try:
            R=pari.ellrank(e, 3)
            lo,hi=int(R[0]),int(R[1]); gens=[E(QQ(P[0]),QQ(P[1])) for P in R[3]]
            r={"rank_lower":lo,"rank_upper":hi}
            if lo==hi:
                sat=E.saturation(gens)[0] if gens else []
                pts=E.integral_points(mw_base=list(sat)) if lo>0 else E.integral_points(mw_base=[])
                sols=[]
                for P in pts:
                    X=ZZ(P[0])
                    if X%d==0:
                        x=X//d; fx=x**3+A*x**2+B*x+1
                        if fx>0 and smooth3(fx): sols.append((int(x),int(fx)))
                r.update(proved=True, sols=sols)
            else: r["proved"]=False
        except Exception as ex:
            r={"error":str(ex)[:150],"proved":False}
        row[d]=r
    out[f"{g1},{g2}"]=row; print(g1,g2,row,flush=True)
json.dump({k:{str(d):v for d,v in r.items()} for k,r in out.items()},open("experiments/twinfix.json","w"),indent=1)
