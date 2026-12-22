import numpy as np, math, json
from math import gcd
N=4000
# r_k(n) by repeated convolution of the 1-square series (floor by floor)
r1=np.zeros(N+1,dtype=object)
for m in range(-int(N**.5),int(N**.5)+1): r1[m*m]+=1
floors={1:r1.copy()}; cur=r1.copy()
for k in range(2,13):
    new=np.zeros(N+1,dtype=object)
    nz=np.nonzero(r1)[0]
    for a in nz: new[a:]+=r1[a]*cur[:N+1-a]
    cur=new; floors[k]=cur.copy()
def sig(n,f): return sum(f(d) for d in range(1,n+1) if n%d==0)
print('Divisibility from stacking squares:')
ok2=all(floors[2][n]==4*sum((1 if d%4==1 else -1 if d%4==3 else 0) for d in range(1,n+1) if n%d==0) for n in range(1,N+1))
ok4=all(floors[4][n]==8*sum(d for d in range(1,n+1) if n%d==0 and d%4) for n in range(1,N+1))
ok8=all(floors[8][n]==16*sum((-1)**(n+d)*d**3 for d in range(1,n+1) if n%d==0) for n in range(1,N+1))
print(f'  floor 2: r_2(n) = 4 x (divisors = 1 mod 4 minus divisors = 3 mod 4): {ok2}')
print(f'  floor 4: r_4(n) = 8 x (sum of divisors not divisible by 4)            : {ok4}')
print(f'  floor 8: r_8(n) = 16 x sum (-1)^(n+d) d^3                            : {ok8}')
print('Multiplicativity (Euler product test): share of coprime odd pairs m,n with mn <= N where r_k(mn) r_k(1) = r_k(m) r_k(n)')
mult={}
pairs=[(m,n) for m in range(3,200,2) for n in range(m+2,200,2) if gcd(m,n)==1 and m*n<=N]
for k in range(1,13):
    f=floors[k]; good=sum(1 for m,n in pairs if f[m*n]*f[1]==f[m]*f[n])
    mult[k]=good/len(pairs); print(f'  floor {k:2d}: {good}/{len(pairs)} = {good/len(pairs):.3f}')
json.dump(dict(div=dict(r2=ok2,r4=ok4,r8=ok8),mult=mult),open('tower.json','w'),indent=1)
