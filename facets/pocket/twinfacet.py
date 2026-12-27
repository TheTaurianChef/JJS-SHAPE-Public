import numpy as np, json
x=4*10**7; lo=int(np.sqrt(x)/2); hi=int(2*np.sqrt(x)); NMAX=hi*hi+3
s=np.ones(NMAX,bool); s[:2]=False; s[4::2]=False
for i in range(3,int(NMAX**.5)+1,2):
    if s[i]: s[i*i::2*i]=False
P=np.flatnonzero(s[lo:hi+1])+lo; n=len(P)
A=P[:,None].astype(np.int64); B=P[None,:].astype(np.int64); Nn=A*B
heart=s[Nn+2].astype(float)
C2=0.6601618; small=[p for p in range(3,51) if s[p]]
head=np.prod([p*(p-2)/(p-1)**2 for p in small]); tail=C2/head
cond=np.full(Nn.shape,2*tail)
for p in small: cond*=np.where((Nn+2)%p==0,0.0,p/(p-1))
fac=((A-1)/(A-2))*((B-1)/(B-2))
feather=cond*fac/np.log(Nn+2.0)
plain=2*C2*fac/np.log(Nn+2.0)
def top(M): 
    e=np.linalg.eigvalsh(M); return float(e[-1]),float(e[0]),e
res=dict(primes=n,entries=n*n,heart_mean=float(heart.mean()),feather_mean=float(feather.mean()))
D=heart-feather; tmax,tmin,eD=top(D)
rng=np.random.default_rng(3); rmax=[];rmin=[]
pr=np.clip(feather,0,1)
for k in range(5):
    R=(rng.random(Nn.shape)<pr).astype(float); R=np.triu(R)+np.triu(R,1).T
    a,b,_=top(R-feather); rmax.append(a); rmin.append(b)
res.update(real_top=tmax,real_bottom=tmin,random_top_mean=float(np.mean(rmax)),random_bottom_mean=float(np.mean(rmin)),random_top_max=float(np.max(rmax)))
c1,_,_=top(heart-plain); res['control_unconditioned_top']=c1
c2,_,_=top(heart-feather*0.97); res['control_tipped3pct_top']=c2
res['ratio_real_to_random']=tmax/np.mean(rmax)
for k,v in res.items(): print(k,v)
json.dump(res,open('experiments/twinfacet.json','w'),indent=1); np.save('experiments/twinfacet_eigs.npy',eD)
