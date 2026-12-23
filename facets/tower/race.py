# The Pikmin race: divisibility vs size up the theta tower (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, json
N=2000; KMAX=64
r1=[0]*(N+1)
for a in range(-45,46):
    if a*a<=N: r1[a*a]+=1
def conv(x,y):
    z=[0]*(N+1)
    for i,xi in enumerate(x):
        if xi:
            for j in range(0,N+1-i):
                if y[j]: z[i+j]+=xi*y[j]
    return z
def v2(n):
    n=abs(n); c=0
    while n%2==0: n//=2; c+=1
    return c
rk=r1[:]; rows=[]
for k in range(1,KMAX+1):
    if k>1: rk=conv(rk,r1)
    vals=[rk[n] for n in range(1,N+1) if rk[n]!=0]
    a=min(v2(v) for v in vals)
    size=max(vals).bit_length()
    small=min(abs(v) for v in vals).bit_length()
    rows.append(dict(k=k,div_bits=a,size_bits=size,smallest_bits=small))
    print(f'floor {k:2d}: every r_k(n) divisible by 2^{a:<2d}  largest r_k(n) has {size:4d} bits  smallest nonzero {small:3d} bits')
json.dump(rows,open('race.json','w'),indent=1)
