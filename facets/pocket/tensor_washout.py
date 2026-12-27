"""Washout (Jason: 'mark where the primes get large before they wash out the rest'): prime wheels from a band of 300
consecutive primes starting at P, mixed with the fixed resonance kernel (lam = 0.5, L = 2) vs unmixed. How much does the
mixing change the wheel sum, and its zero-hearing, as P grows? Predicted washout where t * gap / p ~ 1 (gap ~ log p)."""
import numpy as np, json
z=np.load('data/zeros1500.npy'); z=z[z>20]; rng=np.random.default_rng(21)
T=rng.uniform(z.min(),z.max(),6000)
S=np.ones(1_200_001,bool); S[:2]=0
for i in range(2,1100):
    if S[i]: S[i*i::i]=0
PR=np.nonzero(S)[0]
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
def wheels(t,ps,M):
    lp=np.log(ps); out=np.zeros(len(t))
    for c in range(0,len(t),500):
        tt=t[c:c+500]; f0=ps[None,:]**-0.5*np.exp(-1j*np.outer(tt,lp))   # (t, p)
        f=f0@M.T; out[c:c+500]=(lp[None,:]*f.real).sum(1)
    return out
res=[]
for P in (10,30,100,300,1000,3000,10000,30000,100000,300000,1000000):
    ps=PR[PR>=P][:300].astype(float); d=np.abs(ps[:,None]-ps[None,:])
    K=np.exp(-d/2); np.fill_diagonal(K,0); K/=K.sum(1,keepdims=True)
    M=np.linalg.matrix_power(0.5*np.eye(len(ps))+0.5*K,2)
    I=np.eye(len(ps))
    row=dict(P=P,mean_gap=float(np.diff(ps).mean()))
    for lo,hi,name in ((20,500,'low'),(1500,1981,'high')):
        tt=T[(T>=lo)&(T<hi)]; wu=wheels(tt,ps,I); wm=wheels(tt,ps,M)
        row['change_'+name]=float(np.linalg.norm(wm-wu)/np.linalg.norm(wu))
        tmid=(lo+hi)/2; row['phase_step_'+name]=float(tmid*np.diff(np.log(ps)).mean())   # t * typical |log p - log q|
    a_u=auc(wheels(z,ps,I),wheels(T,ps,I)); a_m=auc(wheels(z,ps,M),wheels(T,ps,M)); row['auc_unmixed']=a_u; row['auc_mixed']=a_m
    res.append(row); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in row.items()},flush=True)
json.dump(res,open('experiments/tensor_washout.json','w'),indent=1)
