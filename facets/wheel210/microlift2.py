# Micro theta lift, bigger test (vectorized): stack two flip-pattern theta pieces; d(m) = coefficient at N = 2m (m odd).
import numpy as np, math, itertools, json
NMAX=4_000_000; R=int(math.isqrt(NMAX))
def leg_arr(n,p):
    r=np.ones_like(n); x=n%p; e=(p-1)//2; v=np.ones_like(n)
    for _ in range(e): v=(v*x)%p
    return np.where(x==0,0,np.where(v==1,1,-1))
pats=list(itertools.product((0,1),repeat=3))
a=np.arange(-R,R+1)
cop=np.gcd(np.abs(a),210)==1
def piece(pat):
    s=np.ones_like(a)
    for f,p in zip(pat,(3,5,7)):
        if f: s=s*leg_arr(np.abs(a)%p if True else a,p)*1
    # psi(a) for negative a: psi(-1)psi(|a|)
    m1=1
    for f,p in zip(pat,(3,5,7)):
        if f: m1*=(1 if pow(p-1,(p-1)//2,p)==1 else -1)
    s=np.where(a<0,m1*s,s)*cop
    e=0 if m1==1 else 1
    return s*(a if e else 1), m1
name=lambda pat:'home' if sum(pat)==0 else 'flip '+'+'.join(str(p) for f,p in zip(pat,(3,5,7)) if f)
idx=a[cop]; 
res=[]
for i,j in itertools.combinations_with_replacement(range(8),2):
    (w1,_),(w2,_)=piece(pats[i]),piece(pats[j])
    w1=w1[cop].astype(np.float64); w2=w2[cop].astype(np.float64)
    c=np.zeros(NMAX+1)
    sq=idx.astype(np.int64)**2
    for k in range(len(idx)):
        N=sq[k]+sq; m=N<=NMAX
        np.add.at(c,N[m],w1[k]*w2[m])
    d=c[2::4][:NMAX//4]   # N = 2m, m odd -> N = 2, 6, 10, ... ; index t -> m = 2t+1
    D=lambda m: d[(m-1)//2]
    ms=[m for m in range(3,2001,2) if D(m)!=0]
    ok=[];tot=0
    for x in ms:
        for y in ms:
            if y<=x or math.gcd(x,y)!=1 or 2*x*y>NMAX: continue
            tot+=1; ok.append(abs(D(x*y)*D(1)-D(x)*D(y))<1e-6*max(1,abs(D(x)*D(y))))
    rate=np.mean(ok) if ok else float('nan')
    res.append(dict(p1=name(pats[i]),p2=name(pats[j]),rate=float(rate),pairs=tot,d1=float(D(1))))
    print(f'{name(pats[i]):>12} x {name(pats[j]):<12} d(1)={D(1):+.0f}  multiplicative on {rate:6.1%} of {tot} coprime pairs',flush=True)
json.dump(res,open('microlift2.json','w'),indent=1)
