import numpy as np, json
N=2*10**6+2; spf=np.zeros(N+1,np.int64)
for i in range(2,N+1):
    if spf[i]==0: spf[i::i]=np.where(spf[i::i]==0,i,spf[i::i])
Om=np.zeros(N+1,np.int64); n=np.arange(N+1); m=n.copy()
while True:
    k=m>1
    if not k.any(): break
    Om[k]+=1; m[k]//=spf[m[k]]
lam=np.where(Om%2==0,1,-1)
ms=np.arange(-(-10**6//6),2*10**6//6)*6; a=ms-1; b=ms+1
isp=lambda v: spf[v]==v
twin=isp(a)&isp(b)
alive=np.ones(len(ms),bool); res={'pairs':int(len(ms)),'twins':int(twin.sum()),'chowla_all':float(np.mean(lam[a]*lam[b])),'stages':[]}
primes=[p for p in range(5,1415) if spf[p]==p]
for p in primes:
    alive&=(a%p!=0)&(b%p!=0)
    if p in (5,7,11,13,29,53,97,127,199,401,701,1009,1409) or p==primes[-1]:
        la,lb=lam[a[alive]],lam[b[alive]]
        st=dict(z=p,survivors=int(alive.sum()),mm=int(((la<0)&(lb<0)).sum()),mixed=int(((la*lb)<0).sum()),pp=int(((la>0)&(lb>0)).sum()),avg_lamlam=float(np.mean(la*lb)),mm_equals_twins=bool(((la<0)&(lb<0)).sum()==twin.sum() and np.all(twin[alive][(la<0)&(lb<0)])))
        res['stages'].append(st); print(st,flush=True)
print('twins',res['twins'],'chowla all pairs',res['chowla_all'])
json.dump(res,open('experiments/sievelambda.json','w'),indent=1)
