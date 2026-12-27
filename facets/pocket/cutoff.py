import numpy as np, json
exec(open('experiments/trim_fresh2.py').read().split("zz=np.loadtxt")[0])
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>2000)&(Z<20000)]
rng=np.random.default_rng(9); zz=np.sort(rng.choice(Z,1500,replace=False)); TT=rng.uniform(2000,20000,3000)
pp=m-1; qq=m+1; wp=np.log(pp)/np.sqrt(pp); wq=np.log(qq)/np.sqrt(qq)
def W(t,mode):
    out=np.empty(len(t))
    for i,tt in enumerate(t):
        if mode=='all': out[i]=(w*np.cos(tt*sp)).sum()
        else:
            on=m>tt
            v=(w[on]*np.cos(tt*sp[on])).sum()
            if mode=='split': v+=(wp[~on]*np.cos(tt*np.log(pp[~on]))+wq[~on]*np.cos(tt*np.log(qq[~on]))).sum()
            out[i]=v
    return out
res={k:auc(W(zz,k),W(TT,k)) for k in ('all','cutoff','split')}
for k,v in res.items(): print(f'{k:7s} {v:.4f}')
print('gears with middle below 20,000 (the ones that bow out somewhere in range):',int((m<20000).sum()),'of',len(m))
json.dump(res,open('experiments/cutoff.json','w'),indent=1)
