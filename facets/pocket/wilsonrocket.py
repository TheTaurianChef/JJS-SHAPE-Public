import json, time, math
from cypari2 import Pari
pari=Pari(); pari.allocatemem(2*10**9)
out={}
# (1) Clement's theorem check
bad=0; twins=0
for n in range(3,5000):
    M=n*(n+2); f=1
    for k in range(2,n): f=f*k%M
    lhs=(4*(f+1)+n)%M==0
    tw=bool(pari.isprime(n)) and bool(pari.isprime(n+2))
    twins+=tw; bad+=(lhs!=tw)
out["clement_check"]=dict(n_tested=4997,twin_pairs=twins,mismatches=bad)
# (2) Wilson rocket
def wq(p):
    return (math.factorial(p-1)+1)//p
def step(p):
    F=pari.factor(wq(p)); return max(int(x) for x in F[0]), len(str(wq(p)))
walks={}
for s in (5,7,11,13,17,19,23):
    w=[s]; t0=time.time()
    while True:
        p=w[-1]
        if p>45 or time.time()-t0>90: break
        try:
            q,digits=step(p)
        except Exception as e:
            break
        w.append(q)
        if q in w[:-1]: break
    walks[s]=w
out["wilson_rocket_walks"]=walks
out["wilson_quotients"]={p:str(wq(p)) for p in (5,7,11,13)}
out["wilson_primes_below_600"]=[p for p in range(3,600) if bool(pari.isprime(p)) and (math.factorial(p-1)+1)%(p*p)==0]
print(json.dumps(out,indent=1)); json.dump(out,open("experiments/wilsonrocket.json","w"),indent=1)
