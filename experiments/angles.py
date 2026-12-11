import numpy as np, math
N=10**7
s=np.ones(N+1,dtype=bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
P=[int(p) for p in np.nonzero(s)[0] if p%4==1]
def two_squares(p):
    g=2
    while pow(g,(p-1)//2,p)!=p-1: g+=1
    r=pow(g,(p-1)//4,p); a,b=p,r
    lim=int(math.isqrt(p))
    while b>lim: a,b=b,a%b
    c=int(math.isqrt(p-b*b)); return b,c
ang=[]
for p in P:
    a,b=two_squares(p)
    t=math.atan2(b,a)
    ang+= [t, math.pi/2-t]      # the prime point and its mirror across the 45-degree line
ang=np.array(ang)
for X in [10**4,10**5,10**6,10**7]:
    k=np.searchsorted(np.repeat(P,2),X,side='right')  # points from primes <= X
    a=np.sort(ang[:k]); n=len(a)
    # discrepancy against uniform on [0, pi/2)
    F=a/(math.pi/2); D=max(np.max(np.arange(1,n+1)/n-F), np.max(F-np.arange(0,n)/n))
    bins=np.histogram(a,bins=8,range=(0,math.pi/2))[0]
    print(f'primes up to {X:>8}: {n//2:>6} primes, {n:>7} points | 8 slices: {list(bins)} | largest slice error {np.abs(bins-n/8).max():.0f} vs sqrt(points) {math.sqrt(n):.0f}')
