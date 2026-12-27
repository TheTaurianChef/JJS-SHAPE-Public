import numpy as np, json
N=10**7; N0=10**4
s=np.ones(N+200,bool); s[:2]=False
for i in range(2,int((N+200)**.5)+1):
    if s[i]: s[i*i::i]=False
P=np.flatnonzero(s[:N+1]); Pset=s.copy()
fake=s[:N+100].copy()
qs=[p+2 for p in P if p>N0 and p+2<=N and s[p+2]]
for q in qs: fake[q]=False
moved=0; dist=[]
for q in qs:
    k=1
    while True:
        r=q+6*k
        if r<N+100 and not fake[r] and not fake[r-2] and not fake[r+2] and not s[r]: fake[r]=True; dist.append(6*k); break
        k+=1
F=np.flatnonzero(fake[:N+1])
print('twin pairs broken',len(qs),'mean slide',np.mean(dist),'primes real',len(P),'fake',len(F),'twins left past N0',int(np.sum(fake[N0:N-1]&fake[N0+2:N+1])))
def psi(pr):
    L=np.zeros(N+1); L[pr]=np.log(pr)
    for p in pr[pr<=int(N**.5)]:
        pk=p*p
        while pk<=N: L[pk]+=np.log(p); pk*=p
    return L
Lr=psi(P); Lf=psi(F)
x=np.arange(1,N+1,dtype=float); cr=np.cumsum(Lr)[1:]; cf=np.cumsum(Lf)[1:]
m=x>=100
rh_r=np.max(np.abs(cr-x)[m]/(np.sqrt(x)*np.log(x)**2)[m]); rh_f=np.max(np.abs(cf-x)[m]/(np.sqrt(x)*np.log(x)**2)[m])
d=np.abs(cf-cr)/np.sqrt(x); dmax=float(d[m].max()); dmean=float(d[m].mean())
print('RH-size real',rh_r,'fake',rh_f,'extra max',dmax,'mean',dmean)
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>2000)&(Z<20000)]
r9=np.random.default_rng(9); zz=np.sort(r9.choice(Z,1500,replace=False)); TT=r9.uniform(2000,20000,3000)
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
X=200000
def S(t,L):
    n=np.flatnonzero(L[:X+1]); w=L[n]/np.sqrt(n); ln=np.log(n)
    return np.array([(w*np.cos(tt*ln)).sum() for tt in t])
ar=auc(S(zz,Lr),S(TT,Lr)); af=auc(S(zz,Lf),S(TT,Lf))
print('prime-sum AUC real',ar,'fake',af)
json.dump(dict(broken=len(qs),mean_slide=float(np.mean(dist)),rh_real=float(rh_r),rh_fake=float(rh_f),extra_max=dmax,extra_mean=dmean,auc_real=ar,auc_fake=af),open('experiments/twinstop.json','w'),indent=1)
