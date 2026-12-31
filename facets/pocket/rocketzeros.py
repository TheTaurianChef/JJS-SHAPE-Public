import numpy as np, json, math, time
from sympy import isprime, factorint, prevprime, nextprime
t0=time.time()
Z=np.load("experiments/zeros13000.npy")
print("zeros:",len(Z),"up to",Z[-1],round(time.time()-t0),"s",flush=True)
def Lam(n):
    f=factorint(n)
    return math.log(list(f)[0]) if len(f)==1 else 0.0
def psiN(x,N):
    g=Z[:N]; lx=math.log(x)
    rho=0.5+1j*g
    s=np.sum(2*np.real(np.exp(rho*lx)/rho))
    return x-s-math.log(2*math.pi)-0.5*math.log(1-x**-2)
def sees(p,N,w=20):
    lo=max(2,p-w); ok=True
    vals={n:psiN(n+0.5,N)-psiN(n-0.5,N) for n in range(lo,p+w+1)}
    for n,d in vals.items():
        truth=Lam(n)>0
        if truth != (d>0.5*math.log(n)): ok=False;break
    return ok, vals[p]
grid=sorted(set(int(x) for x in np.geomspace(10,len(Z),60)))
def need(p):
    for N in grid:
        ok,_=sees(p,N)
        if ok:
            # require it to stay right at the next two grid points
            later=[g for g in grid if g>N][:2]
            if all(sees(p,g)[0] for g in later): return N, float(Z[N-1])
    return None, None
rocket=[5,53,71,1867, 11,167]
import random; random.seed(2)
out={"zeros_used":len(Z),"T_max":float(Z[-1]),"rocket":{},"control":{}}
for p in rocket:
    N,T=need(p); out["rocket"][p]=(N,T); print("rocket",p,"zeros",N,"height",T,flush=True)
for p in rocket:
    ctl=[nextprime(p+random.randint(1,max(3,p//5))) for _ in range(5)]
    for q in ctl:
        N,T=need(q); out["control"][q]=(N,T); print("control",q,"zeros",N,"height",T,flush=True)
pts=[(p,T) for d in (out["rocket"],out["control"]) for p,(N,T) in d.items() if T]
lp=np.log([p for p,_ in pts]); lT=np.log([T for _,T in pts])
a,b=np.polyfit(lp,lT,1); out["fit_T_vs_p"]={"exponent":a,"const":math.exp(b)}
print("fit: T ~ %.2f * p^%.3f"%(math.exp(b),a))
def Nzeros(T): return T/(2*math.pi)*math.log(T/(2*math.pi*math.e))+7/8
for p in [1867, 361153621, 1306709957243, 111033656449]:
    T=math.exp(b)*p**a; out.setdefault("extrapolate",{})[p]={"height":T,"zeros":Nzeros(T)}
    print("rocket prime",p,"needs height ~%.3g, about %.3g zeros"%(T,Nzeros(T)))
json.dump(out,open("experiments/rocketzeros.json","w"),indent=1,default=str)
