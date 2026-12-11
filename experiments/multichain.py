import math
from math import gcd
def chain(a,b,n):
    N=a*a+b*b; t=2*a; U=[0,1]
    for k in range(n): U.append(t*U[-1]-N*U[-2])
    return U
def lcm(x,y): return x//gcd(x,y)*y
alphas=[(a,b) for a in range(1,40) for b in range(1,a) if gcd(a,b)==1 and (a+b)%2==1]
alphas.sort(key=lambda ab: ab[0]**2+ab[1]**2)
def primes(n): return [p for p in range(2,n+1) if all(p%d for d in range(2,int(p**.5)+1))]
print('chains available',len(alphas))
for n in [50,100,200]:
    P=primes(n+1)
    F=sum(math.log(p) for p in P if p>2)   # every odd prime is forced (split at p-1 or inert at p+1)
    print(f'n={n}: forced weight {F:.1f}')
    for m in [1,2,4,8,16,32,64]:
        As=alphas[:m]; Cs=[chain(a,b,n) for a,b in As]
        D=1
        for k in range(1,n+1):
            g=0
            for C in Cs: g=gcd(g,abs(C[k]))
            D=lcm(D,g)
        size=math.log(D)
        print(f'   chains={m:>3}  log(squeezed binding)={size:10.1f}  loss={size-F:10.1f}  loss per step={(size-F)/n:8.3f}')
