import numpy as np, math, json, gmpy2
from sympy import primerange, prevprime, nextprime, factorint
Z=np.load("experiments/zeros13000.npy")
def lpf(n): return max(factorint(n))
def N_of(p):
    v=prevprime(p)*p*nextprime(p)+1
    while v%2==0: v//=2
    return v
land=set()
for p in primerange(5,30000):
    q=lpf(N_of(p))
    if 100<=q<=3000: land.add(q)
P=[q for q in primerange(100,3001)]
x=np.array(P,float)
def jump(x,N):
    g=Z[:N]; out=np.zeros_like(x)
    for lo in range(0,N,2000):
        rho=0.5+1j*g[lo:lo+2000]
        for sgn,xx in ((1,x+0.5),(-1,x-0.5)):
            out+=-sgn*np.sum(2*np.real(np.exp(np.outer(np.log(xx),rho))/rho),axis=1)
    return out+1-0.5*np.log((1-(x+0.5)**-2)/(1-(x-0.5)**-2))
isl=np.array([q in land for q in P]); res={"landings":int(isl.sum()),"others":int((~isl).sum())}
rng=np.random.default_rng(0)
for N in (1000,3000,6000,len(Z)):
    err=np.abs(jump(x,N)-np.log(x))/np.log(x)
    # compare within size bands so size doesn't bias
    bands=np.digitize(x,[200,400,800,1600]); diff=[];w=[]
    obs=np.mean(err[isl])-np.mean(err[~isl])
    perm=[]
    for _ in range(2000):
        s=isl.copy()
        for b in np.unique(bands):
            m=bands==b; s[m]=rng.permutation(s[m])
        perm.append(np.mean(err[s])-np.mean(err[~s]))
    perm=np.array(perm); z=(obs-perm.mean())/perm.std()
    res[N]={"height":float(Z[N-1]),"err_rocket":float(err[isl].mean()),"err_other":float(err[~isl].mean()),"z":float(z)}
    print(N,"zeros (height %.0f): rocket error %.4f, other primes %.4f, z = %.2f"%(Z[N-1],err[isl].mean(),err[~isl].mean(),z),flush=True)
print(res["landings"],"rocket landings,",res["others"],"other primes")
json.dump(res,open("experiments/rocketzeros2.json","w"),indent=1)
