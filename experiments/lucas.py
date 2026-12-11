import math
def primerange(a,b):
    return [p for p in range(max(2,a),b) if all(p%q for q in range(2,int(p**.5)+1))]
# Lucas sequence with roots 1+i, 1-i (the Gaussian / square-grid CM type): U_0=0, U_1=1, U_{k+2}=2U_{k+1}-2U_k
def U(K):
    u=[0,1]
    for k in range(2,K+1): u.append(2*u[-1]-2*u[-2])
    return u
K=600; u=U(K)
L=1; rows=[]
for k in range(1,K+1):
    if u[k]!=0: L=L*abs(u[k])//math.gcd(L,abs(u[k]))
    if k in (50,100,200,300,400,600):
        inert=sum(math.log(p) for p in primerange(3,k) if p%4==3)
        # how many inert primes p<=k-1 actually divide L (rank divides p+1)
        div=sum(1 for p in primerange(3,k) if p%4==3 and L%p==0); tot=sum(1 for p in primerange(3,k) if p%4==3)
        # multiplicity reached at inert primes
        mult=min((lambda p: (lambda v: v)(next(e for e in range(1,60) if L%(p**(e+1))!=0)))(p) for p in primerange(3,k) if p%4==3)
        rows.append((k,math.log(L),inert,div,tot,mult))
print('K | log size of lcm(U_1..U_K) | inert-prime target sum log p (p<K, p=3 mod 4) | ratio | inert primes dividing | smallest multiplicity')
for k,lL,inert,d,t,mu in rows:
    print(f'{k:>4} | {lL:12.1f} | {inert:8.1f} | {lL/inert:7.1f} | {d}/{t} | {mu}')
print('size / K^2 at K=600:', rows[-1][1]/600**2, ' predicted 3 log(sqrt 2)/pi^2 =', 3*math.log(math.sqrt(2))/math.pi**2)
