import math
from math import gcd, log
N=2000
def primes(m):
    s=bytearray([1])*(m+1); s[0:2]=b'\0\0'
    for i in range(2,int(m**.5)+1):
        if s[i]: s[i*i::i]=bytearray(len(s[i*i::i]))
    return [i for i in range(m+1) if s[i]]
P=primes(N+2)
c=3/math.pi**2*log(2)
L=1
for n in range(1,N+1):
    L=L//gcd(L,2**n-1)*(2**n-1)
    if n in (100,500,1000,2000):
        S=log(L); small=0.0; Lr=L
        for p in P:
            if p>n+1: break
            while Lr%p==0: Lr//=p; small+=log(p)
        theta=sum(log(p) for p in P if 2<p<=n+1)
        print(n, f'{S:,.0f}', f'{c*n*n:,.0f}', f'{S-c*n*n:,.0f}', f'{small:,.0f}', f'{theta:,.0f}', f'{log(Lr):,.0f}')
print('c=',c)
