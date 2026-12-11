import math
def primerange(a,b): return [p for p in range(max(2,a),b) if all(p%q for q in range(2,int(p**.5)+1))]
# Non-degenerate Lucas sequence with roots 2+i, 2-i (discriminant -4, the Gaussian/square-grid CM type)
K=700; u=[0,1]
for k in range(2,K+1): u.append(4*u[-1]-5*u[-2])
def vp(n,p):
    e=0
    while n%p==0: n//=p; e+=1
    return e
L=1
print(' K | log lcm(U_1..U_K) | target: sum of log p, inert p < K | size / target | inert primes caught | size / K^2')
for k in range(1,K+1):
    L=L*abs(u[k])//math.gcd(L,abs(u[k]))
    if k in (50,100,200,400,700):
        inert=[p for p in primerange(3,k) if p%4==3]
        tgt=sum(math.log(p) for p in inert); caught=sum(1 for p in inert if L%p==0)
        lL=math.log(L)
        print(f'{k:>4} | {lL:10.1f} | {tgt:8.1f} | {lL/tgt:7.1f} | {caught}/{len(inert)} | {lL/k**2:.4f}')
print('prediction for size/K^2: 3*log|2+i|/pi^2 =',round(3*math.log(math.sqrt(5))/math.pi**2,4))
# share of the lcm's size that comes from inert primes at K=700
inert=[p for p in primerange(3,K) if p%4==3]
share=sum(vp(L,p)*math.log(p) for p in inert)/math.log(L)
print(f'share of log lcm coming from inert primes (with multiplicity) at K={K}: {share:.3%}')
