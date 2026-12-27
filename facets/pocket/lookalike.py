import numpy as np, json
N=2000030
spf=np.zeros(N+1,np.int64)
for i in range(2,N+1):
    if spf[i]==0: spf[i::i][spf[i::i]==0]=i
def omega(n):  # number of prime factors with multiplicity
    k=0
    while n>1: n//=spf[n]; k+=1
    return k
ms=np.arange(334,333336)*6                     # middles 6m from ~2000 to 2,000,000
lo=ms-1; hi=ms+1
om_lo=np.array([omega(int(x)) for x in lo]); om_hi=np.array([omega(int(x)) for x in hi])
kind=np.full(len(ms),'other',dtype=object)
kind[(om_lo==1)&(om_hi==1)]='A'; kind[((om_lo==1)&(om_hi==2))|((om_lo==2)&(om_hi==1))]='B'; kind[(om_lo==2)&(om_hi==2)]='C'
A=ms[kind=='A']; print('real twin pairs:',len(A))
rng=np.random.default_rng(71)
def match(pool,targets):
    pool=np.sort(pool); used=np.zeros(len(pool),bool); out=[]
    for t in targets:
        i=np.searchsorted(pool,t); best=None
        for j in range(max(0,i-50),min(len(pool),i+50)):
            if not used[j] and (best is None or abs(pool[j]-t)<abs(pool[best]-t)): best=j
        used[best]=True; out.append(pool[best])
    return np.array(out)
sets={'A real twins':A,'B prime + two-prime product':match(ms[kind=='B'],A),'C both two-prime products':match(ms[kind=='C'],A),
      'D random spoke pairs':np.sort(rng.choice(ms,len(A),replace=False))}
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>2000)&(Z<20000)]
r9=np.random.default_rng(9); zz=np.sort(r9.choice(Z,1500,replace=False)); TT=r9.uniform(2000,20000,3000)
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
def W(t,mid):
    mid=mid.astype(float); p=mid-1; q=mid+1; m=np.sqrt(p*q); w=np.log(p*q+1)/np.sqrt(m); sp=np.log(m)
    wp,wq=np.log(p)/np.sqrt(p),np.log(q)/np.sqrt(q); out=np.empty(len(t))
    for i,tt in enumerate(t):
        on=m>tt; out[i]=(w[on]*np.cos(tt*sp[on])).sum()+(wp[~on]*np.cos(tt*np.log(p[~on]))+wq[~on]*np.cos(tt*np.log(q[~on]))).sum()
    return out
res={}
for k,v in sets.items():
    res[k]=dict(auc=auc(W(zz,v),W(TT,v)),mean_middle=float(v.mean())); print(f'{k:32s} AUC {res[k]["auc"]:.4f}   (mean middle {int(v.mean()):,})',flush=True)
json.dump(res,open('experiments/lookalike.json','w'),indent=1)
