import math, time
from math import gcd, log
N=2000
V=[0,1]
for k in range(N+1): V.append(5*V[-1]-7*V[-2])
V=[abs(v) for v in V]
def primes(m):
    s=bytearray([1])*(m+1); s[0:2]=b'\0\0'
    for i in range(2,int(m**.5)+1):
        if s[i]: s[i*i::i]=bytearray(len(s[i*i::i]))
    return [i for i in range(m+1) if s[i]]
P=primes(N+2)
c=3/math.pi**2*math.log(math.sqrt(7))
L=1; rows=[]
t=time.time()
for n in range(1,N+1):
    L=L//gcd(L,V[n])*V[n]
    if n in (100,500,1000,2000):
        S=log(L)
        # split lcm into small-prime part (p <= n+1) and large-prime part
        small=0.0; Lr=L
        for p in P:
            if p>n+1: break
            e=0
            while Lr%p==0: Lr//=p; e+=1
            small+=e*log(p)
        large=log(Lr) if Lr>1 else 0
        I=sum(log(p) for p in P if p%3==2 and p+1<=n)
        Sp=sum(log(p) for p in P if p%3==1 and p-1<=n)
        rows.append((n,S,c*n*n,S-c*n*n,I,n/2,I-n/2,Sp,small,large))
print('c =',c, 'time',time.time()-t)
for r in rows: print(' | '.join(f'{v:,.1f}' for v in r))
