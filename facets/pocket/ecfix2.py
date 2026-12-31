import json
from sage.all__sagemath_schemes import EllipticCurve, ZZ, QQ
g1,g2=12,12; A=g2-g1; B=-g1*g2; d=3
E=EllipticCurve([0,d*A,0,d*d*B,d**3]); out={}
r=E.rank(only_use_mwrank=False, proof=True); out["rank_proved"]=int(r)
out["analytic_rank"]=int(E.analytic_rank())
P=E(QQ(-46)/8, QQ(683)/8)
sat,index,reg=E.saturation([P]); out["saturated_gen"]=str(sat[0]); out["saturation_index"]=int(index)
out["torsion_order"]=int(E.torsion_order())
pts=E.integral_points(mw_base=list(sat)); out["integral_points"]=[str(p) for p in pts]
sols=[]
for Q in pts:
    X=ZZ(Q[0])
    if X%3==0:
        x=X//3; fx=x**3+A*x**2+B*x+1; n=abs(fx)
        while n and n%2==0: n//=2
        while n and n%3==0: n//=3
        if fx>0 and n==1: sols.append([int(x),int(fx)])
out["sols"]=sols; print(out); json.dump(out,open("experiments/ecfix2.json","w"),indent=1)
