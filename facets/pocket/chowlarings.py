import numpy as np, json, mpmath as mp
N=10**7+3; spf=np.zeros(N+1,np.int64)
for i in range(2,int(N**.5)+1):
    if spf[i]==0: spf[i*i::i]=np.where(spf[i*i::i]==0,i,spf[i*i::i])
n=np.arange(N+1); spf[spf==0]=n[spf==0]
Om=np.zeros(N+1,np.int8); m=n.copy()
while True:
    k=np.flatnonzero(m>1)
    if not len(k): break
    Om[k]+=1; m[k]//=spf[m[k]]
lam=np.where(Om%2==0,1,-1).astype(np.int8); prod=(lam[1:N-1].astype(np.int32)*lam[3:N+1])  # n=1..N-2
res={'rings':{}}
for q in (6,30,210):
    for Nn in (10**5,10**6,10**7):
        v=prod[:Nn]; idx=np.arange(1,Nn+1)
        avgs=[float(v[idx%q==a].mean()) for a in range(q)]
        res['rings'][f'q{q} N{Nn}']=dict(max_abs=float(np.max(np.abs(avgs))),spread=float(np.std(avgs)),overall=float(v.mean()))
        print(q,Nn,res['rings'][f'q{q} N{Nn}'],flush=True)
def kron(d,a):
    # Kronecker symbol (d/a)
    if a==0: return 1 if abs(d)==1 else 0
    r=1
    if a<0:
        a=-a
        if d<0: r=-r
    while a%2==0:
        a//=2
        if d%2==0: return 0
        if d%8 in (3,5): r=-r
    # Jacobi (d/a) for odd a
    d%=a; t=1
    while d:
        while d%2==0:
            d//=2
            if a%8 in (3,5): t=-t
        d,a=a,d
        if d%4==3 and a%4==3: t=-t
        d%=a
    return r*t if a==1 else 0
def sqfree(x):
    x=abs(x); p=2
    while p*p<=x:
        if x%(p*p)==0: return False
        p+=1
    return True
fund=[d for d in range(-1000,1001) if d not in (0,1) and ((d%4==1 and sqfree(d)) or (d%4==0 and (d//4)%4 in (2,3) and sqfree(d//4)))]
mp.mp.dps=15; vals={}
for d in fund:
    q=abs(d); s=mp.mpf(0.5)
    L=sum(kron(d,a)*mp.zeta(s,mp.mpf(a)/q) for a in range(1,q+1) if kron(d,a))*q**(-s)
    vals[d]=float(L)
mn=min(vals,key=lambda d:abs(vals[d]))
res['L_half']=dict(count=len(vals),zeros=sum(1 for v in vals.values() if abs(v)<1e-8),negative=sum(1 for v in vals.values() if v<0),smallest_d=mn,smallest=vals[mn],largest=max(vals.values()))
print(res['L_half'])
json.dump(res,open('experiments/chowlarings.json','w'),indent=1); np.save('experiments/chowlarings_L.npy',np.array(list(vals.items())))
