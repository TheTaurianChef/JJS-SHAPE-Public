import numpy as np, math
N=10**7
s=np.ones(N+1,dtype=bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
P=np.nonzero(s)[0]
lam=np.zeros(N+1)
for p in P:
    pk=p
    while pk<=N: lam[pk]=math.log(p); pk*=p
n=np.arange(N+1)
def mu(q):
    m=1; d=2; x=q
    while d*d<=x:
        if x%d==0:
            x//=d
            if x%d==0: return 0
            m=-m
        d+=1
    if x>1: m=-m
    return m
def phi(q): return sum(1 for k in range(1,q+1) if math.gcd(k,q)==1)
for q in [2,3,5,6,7,30,210,4,9]:
    z=np.exp(2j*math.pi*n/q)
    cum=np.cumsum(lam*z)
    row=[]
    for x in [10**5,10**6,10**7]:
        main=mu(q)/phi(q)*x
        rem=cum[x]-main
        row.append(f'x=1e{int(math.log10(x))}: main {main:>12.0f}  leftover/sqrt(x) {abs(rem)/math.sqrt(x):.3f}')
    print(f'q={q:>3} mu={mu(q):>2} phi={phi(q):>3} | '+' | '.join(row))
