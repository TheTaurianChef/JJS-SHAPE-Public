import numpy as np, json
from itertools import combinations
x=10**7; L=x; H=x+10**6
spf=np.zeros(H+1,np.int64)
for i in range(2,int(H**.5)+1):
    if spf[i]==0: spf[i*i::i]=np.where(spf[i*i::i]==0,i,spf[i*i::i])
def fac(n):
    f=[]
    while n>1:
        p=int(spf[n]) or n; f.append(p); n//=p
    return f
def movable(f,lo,hi):
    k=len(f)
    if k==1: return False
    seen=set()
    for r in range(1,k):
        for c in combinations(range(k),r):
            v=1
            for i in c: v*=f[i]
            if lo<=v<=hi: return True
    return False
W=(x**(1/3),x**0.4); byO={}
for n in range(L,H):
    f=fac(n); o=min(len(f),8)
    if len(f)>14: m=True
    else: m=movable(f,*W)
    a=byO.setdefault(o,[0,0]); a[0]+=1; a[1]+=m
rank={str(o):dict(count=v[0],movable_share=v[1]/v[0]) for o,v in sorted(byO.items())}
for o,v in rank.items(): print('Omega',o,v)
# two-prime survivors in [x,2x]
z=271; res2={}
P=np.flatnonzero(spf[:int(2*x/z)+1]==0)[2:]  # primes up to 2x/z (spf=0 means prime here)
mid=P[P>z]; A=[]
for a in mid[mid*mid<=2*x]:
    b=mid[(mid>=a)&(mid*a>=x)&(mid*a<=2*x)]
    A.append(np.full(len(b),a))
A=np.concatenate(A).astype(float); bal=A>x**0.45
for top in (0.4,0.45,0.5):
    inW=(A>=x**(1/3))&(A<=x**top)   # a two-prime product is movable only if a (or b) lies in W
    res2[str(top)]=dict(window=f'[x^(1/3), x^{top}]',all_products_movable=float(inW.mean()),middle_band_movable=float(inW[bal].mean()))
    print(top,res2[str(top)])
json.dump(dict(rank_by_omega=rank,two_prime=res2),open('experiments/resort.json','w'),indent=1)
