import numpy as np, json
P=[2,3,5,7,11,13,17,19]
# part j: values phi; shell index where it first appears: shell 1 has 2*3 (phi(6)=2), shell k (k>=2) adds prime P[k]
def parts(K): return [(np.log2(2),1)]+[(np.log2(P[k]-1),k) for k in range(2,K+1)]
G=np.random.default_rng(0).normal(size=(200000,3))
def W(X): return float(np.sqrt(2*np.pi)*np.max(G@X.T,axis=1).mean()) if len(X)>1 else 0.0
def price(sites,K): return sum(lb*W(sites[k-1:K]) for lb,k in parts(K))
rng=np.random.default_rng(1); res={}
for K in range(3,8):
    radial=np.array([[0,0,r] for r in range(1,K+1)],float)
    pr=price(radial,K); exact=sum(lb*(K-k) for lb,k in parts(K))
    rnd=[]
    for _ in range(200):
        u=rng.normal(size=(K,3)); u/=np.linalg.norm(u,axis=1)[:,None]; rnd.append(price(u*np.arange(1,K+1)[:,None],K))
    res[K]=dict(radial=pr,radial_exact=exact,random_mean=float(np.mean(rnd)),random_min=float(np.min(rnd)))
    print(K,'radial %.3f (exact %.3f)  random mean %.2f  best of 200 %.2f'%(pr,exact,np.mean(rnd),np.min(rnd)),flush=True)
json.dump(res,open('experiments/onionwire.json','w'),indent=1)
