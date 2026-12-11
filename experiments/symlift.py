import math
def a_of(p):
    if p==2: return 0
    return -sum((0 if (x**3-x)%p==0 else (1 if pow((x**3-x)%p,(p-1)//2,p)==1 else -1)) for x in range(p))
def S(p,K):
    a=a_of(p); s=[1,a]
    for k in range(1,K): s.append(a*s[-1]-p*s[-2])
    return s
def vp(x,p):
    if x==0: return None
    e=0
    while x%p==0: x//=p; e+=1
    return e
P=[p for p in range(3,200) if all(p%d for d in range(2,int(p**.5)+1))]
K=8
print('p  type   a(p)   valuation of S_k(p) for k=1..8   (None = exactly 0)')
for p in [3,7,11,19,23,5,13,17,29,37]:
    s=S(p,K); t='inert' if p%4==3 else 'split'
    print(p,t,s[1],[vp(s[k],p) for k in range(1,K+1)])
# check over all primes < 200
ok_inert=all((S(p,K)[k]==0 if k%2 else vp(S(p,K)[k],p)==k//2) for p in P if p%4==3 for k in range(1,K+1))
ok_split=all(vp(S(p,K)[k],p)==0 for p in P if p%4==1 for k in range(1,K+1))
print('all inert p<200: odd k exactly 0, even k exactly p^(k/2):',ok_inert)
print('all split p<200: S_k never divisible by p:',ok_split)
# size vs forced at level k, primes up to X
X=199
for k in [2,4,6,8]:
    size=sum(math.log(abs(S(p,K)[k])) for p in P if S(p,K)[k]!=0)
    forced=sum((k//2)*math.log(p) for p in P if p%4==3)
    inert_size=sum(math.log(abs(S(p,K)[k])) for p in P if p%4==3)
    split_size=size-inert_size
    print(f'k={k}: inert size {inert_size:.1f} = forced {forced:.1f};  split size {split_size:.1f} unforced')
