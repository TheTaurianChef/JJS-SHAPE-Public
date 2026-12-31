import json, math, random, numpy as np, time
from cypari2 import Pari
pari=Pari(); pari.allocatemem(2*10**9)
LIM=3*10**6
P=[int(x) for x in pari.primes(pari.primepi(LIM+200))]
random.seed(5)
def stats(trip):
    a,c,b=trip; N=a*c*b+1
    while N%2==0: N//=2
    F=pari.factor(N); ps=[int(x) for x in F[0]]; es=[int(x) for x in F[1]]
    Om=sum(es); k=len(ps)-1   # largest prime is last
    Rom=Om-es[-1]
    return Om, Rom, len(ps)-1
real=[]; ctrl=[]; t0=time.time()
for i in range(2,len(P)-1):
    a,c,b=P[i-1],P[i],P[i+1]
    if c>LIM: break
    real.append(stats((a,c,b)))
    # control: random primes from a window around c (not the neighbours)
    lo=max(2,i-200); hi=min(len(P)-1,i+200)
    a2=P[random.randrange(lo,hi)]; b2=P[random.randrange(lo,hi)]
    ctrl.append(stats((a2,c,b2)))
def summ(arr):
    A=np.array(arr); lamN=(-1.0)**A[:,0]; lamR=(-1.0)**A[:,1]; dist=A[:,2]
    n=len(A)
    return dict(n=n, mean_lambda_N=float(lamN.mean()), se_N=float(lamN.std()/math.sqrt(n)),
                mean_lambda_R=float(lamR.mean()), se_R=float(lamR.std()/math.sqrt(n)),
                R_is_1=float((A[:,1]==0).mean()), R_one_prime=float((A[:,1]==1).mean()), R_two_primes=float((A[:,1]==2).mean()),
                R_three_plus=float((A[:,1]>=3).mean()), mean_distinct_left=float(dist.mean()))
out=dict(real=summ(real), control=summ(ctrl), seconds=round(time.time()-t0))
for k in ("mean_lambda_N","mean_lambda_R","R_one_prime","R_two_primes"):
    r=out["real"][k]; c=out["control"][k]
    if k.startswith("mean"):
        se=math.hypot(out["real"]["se_"+k[-1]], out["control"]["se_"+k[-1]])
    else:
        n=out["real"]["n"]; se=math.sqrt(r*(1-r)/n + c*(1-c)/n)
    out["z_"+k]=(r-c)/se
print(json.dumps(out,indent=1)); json.dump(out,open("experiments/rocketsand_3e6.json","w"),indent=1)
