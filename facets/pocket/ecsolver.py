"""All integral points on E_d: Y^2 = X^3 + dA X^2 + d^2 B X + d^3 for the open gap patterns; see notes 31 Dec."""
import json, sys, time
from sage.all__sagemath_schemes import EllipticCurve, ZZ, factor, is_prime
pats=[(2,6),(2,12),(4,8),(6,4),(6,6),(6,10),(6,12),(8,6),(8,12),(10,2),(12,4),(12,6),(12,12)]
if len(sys.argv)>1: pats=[tuple(map(int,a.split(','))) for a in sys.argv[1:]]
def smooth3(n):
    n=abs(n)
    if n==0: return False
    while n%2==0: n//=2
    while n%3==0: n//=3
    return n==1
out={}
for g1,g2 in pats:
    A=g2-g1; B=-g1*g2; row={"curves":{}}; t0=time.time(); allsol=[]; ok=True
    for d in (1,2,3,6):
        E=EllipticCurve([0,d*A,0,d*d*B,d**3])
        try:
            r=E.rank(proof=True); pts=E.integral_points()
        except Exception as e:
            row["curves"][d]={"error":str(e)[:200]}; ok=False; continue
        sols=[]
        for P in pts:
            X=ZZ(P[0])
            if X%d: continue
            x=X//d; fx=x**3+A*x**2+B*x+1
            if fx>0 and smooth3(fx): sols.append([int(x),int(fx)])
        allsol+=sols
        row["curves"][d]={"rank":int(r),"integral_points":len(pts),"x_with_f_3smooth":sols}
    real=[s for s in allsol if s[1]%3==0 and s[0]>5 and is_prime(s[0]) and is_prime(s[0]-g1) and is_prime(s[0]+g2)]
    row["all_3smooth_solutions"]=sorted(set(map(tuple,allsol)))
    row["real_seed_solutions"]=real
    row["proved"]= ok and not real
    row["seconds"]=round(time.time()-t0)
    out[f"{g1},{g2}"]=row
    print(g1,g2,"proved" if row["proved"] else "NOT proved", "solutions:",row["all_3smooth_solutions"], {d:row["curves"][d].get("rank",row["curves"][d].get("error")) for d in row["curves"]}, row["seconds"],"s",flush=True)
    json.dump(out,open("experiments/ecsolver.json","w"),indent=1)
