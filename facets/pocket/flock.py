import numpy as np, json
z=np.load('data/zeros1500.npy'); z=z[z>20]; rng=np.random.default_rng(41); T=rng.uniform(z.min(),z.max(),20000)
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return s
S=primes(30005); p=np.array([q for q in range(2000,30000) if S[q] and S[q+2]],float); q=p+2
om=np.log(np.sqrt(p*q)); w=np.log(p)/np.sqrt(p)+np.log(q)/np.sqrt(q)
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
dt=0.004; tg=np.arange(0,z.max()+1,dt)
def run(K,mode):
    ph=np.zeros(len(om)); Wg=np.empty(len(tg))
    for i,t in enumerate(tg):
        Wg[i]=(w*np.cos(ph)).sum()
        if K==0: pull=0
        elif mode=='fish':
            Z=np.mean(np.exp(1j*ph)); pull=np.abs(Z)*np.sin(np.angle(Z)-ph)
        else:
            pull=np.zeros(len(ph)); pull[1:]+=np.sin(ph[:-1]-ph[1:]); pull[:-1]+=np.sin(ph[1:]-ph[:-1])
        ph=ph+dt*(om+K*pull)
    return np.interp(z,tg,Wg),np.interp(T,tg,Wg)
res={}
a,b=run(0,'fish'); res['K=0']=auc(a,b); print('no pull       ',round(res['K=0'],4))
for mode in ('fish','birds'):
    for K in (0.003,0.01,0.03,0.1):
        a,b=run(K,mode); res[f'{mode} K={K}']=auc(a,b); print(f'{mode:5s} K={K:<6}',round(res[f"{mode} K={K}"],4),flush=True)
json.dump(res,open('experiments/flock.json','w'),indent=1)
