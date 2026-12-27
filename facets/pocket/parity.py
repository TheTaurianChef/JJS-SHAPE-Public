import numpy as np, json
src=open('experiments/fingerprint.py').read().split("res={}")[0].replace("X=12000","X=12100"); exec(src)
D=dens(Z); Dn=lambda k: D[k-2]
Nn=12100; spf=np.zeros(Nn+1,int)
for i in range(2,Nn+1):
    if spf[i]==0: spf[i::i]=np.where(spf[i::i]==0,i,spf[i::i])
def omega(k):
    c=0
    while k>1: p=spf[k]; k//=p; c+=1
    return c
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float((r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
ks=np.array([k for k in range(101,12001) if k%6 in (1,5)]); om=np.array([omega(k) for k in ks]); v=np.array([Dn(k) for k in ks])
res={'single':{},'pairs':{}}
for lo,hi in [(100,3000),(3000,6000),(6000,12000)]:
    s=(ks>=lo)&(ks<hi)
    res['single'][f'{lo}-{hi}']=dict(primes_vs_2=auc(v[s&(om==1)],v[s&(om==2)]),two_vs_3plus=auc(v[s&(om==2)],v[s&(om>=3)]),n_two=int((s&(om==2)).sum()))
ms=np.arange(102,12000,6); sc=np.array([Dn(m-1)*Dn(m+1) for m in ms]); o1=np.array([omega(m-1) for m in ms]); o2=np.array([omega(m+1) for m in ms])
A=(o1==1)&(o2==1); B=((o1==1)&(o2==2))|((o1==2)&(o2==1)); C=(o1==2)&(o2==2)
for lo,hi in [(100,3000),(3000,6000),(6000,12000)]:
    s=(ms>=lo)&(ms<hi)
    res['pairs'][f'{lo}-{hi}']=dict(twins_vs_prime_plus_2=auc(sc[s&A],sc[s&B]),twins_vs_both_2=auc(sc[s&A],sc[s&C]),nA=int((s&A).sum()),nB=int((s&B).sum()),nC=int((s&C).sum()))
res['143 (11x13) score vs twin neighbours']=dict(D143=float(Dn(143)),D139=float(Dn(139)),D149=float(Dn(149)),D151=float(Dn(151)))
for k,x in res.items(): print(k,x)
json.dump(res,open('experiments/parity.json','w'),indent=1)
np.save('experiments/parity_single.npy',np.c_[ks,om,v])
