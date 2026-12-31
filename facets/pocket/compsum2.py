import numpy as np, gmpy2, json
from sympy import sieve
N=10**8; isp=np.zeros(N+200,bool); isp[np.array(list(sieve.primerange(2,N+200)))]=True
idx=np.nonzero(isp[:-2]&isp[2:])[0]; t=idx[idx>=5]
n=np.arange(len(isp),dtype=np.int64); cs=np.cumsum(np.where(isp,0,n))
out={}
for name,lo,hi in (("below 1e6",5,10**6),("fresh 1e6-1e8",10**6,10**8)):
    tt=t[(t>=lo)&(t<hi)]; a=tt[:-1]; b=tt[1:]
    S=cs[b-1]-cs[a]; V=S+1
    pr=np.array([gmpy2.is_prime(int(v)) for v in V])
    odd=V%2==1
    # chance: an odd number of that size with no factor 2 is prime ~ 2/ln V; also mod 3
    exp_odd=np.sum(2/np.log(V[odd].astype(float)))
    out[name]=dict(pairs=int(len(V)),primes=int(pr.sum()),odd_values=int(odd.sum()),expected_if_random_odd=float(exp_odd),
                   first_primes=[(int(x),int(y),int(v)) for x,y,v,p in zip(a,b,V,pr) if p][:6])
    print(name,out[name],flush=True)
json.dump(out,open("experiments/compsum2.json","w"),indent=1)
