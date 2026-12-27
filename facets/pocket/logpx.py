import numpy as np, json
z=np.load('data/zeros1500.npy'); z=z[z>20]; rng=np.random.default_rng(51); T=rng.uniform(z.min(),z.max(),20000)
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return s
S=primes(30005); p=np.array([q for q in range(2000,30000) if S[q] and S[q+2]],float); q=p+2; m=np.sqrt(p*q)
w=np.log(p)/np.sqrt(p)+np.log(q)/np.sqrt(q)
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
def W(t,amp,speed): return (amp[None]*np.cos(np.outer(t,speed))).sum(1)
res={}
for name,X in (('plain gear',None),('x = own middle m',m),('x = fixed 30,000',np.full(len(m),30000.0))):
    if X is None: amp,sp=w,np.log(m)
    else:
        r=np.log(p)/X; amp=w*r**-0.5; sp=np.log(m)-np.log(r)
    res[name]=auc(W(z,amp,sp),W(T,amp,sp)); print(f'{name:18s} AUC {res[name]:.4f}')
json.dump(res,open('experiments/logpx.json','w'),indent=1)
