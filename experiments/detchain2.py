import math
from detchain import chain, alphas, bareiss, vp
def primes(n): return [p for p in range(2,n+1) if all(p%d for d in range(2,int(p**.5)+1))]
for m in [24,32,48,64]:
    rows=[chain(a,b,m)[1:m+1] for a,b in alphas[:m]]
    D=abs(bareiss(rows))
    if D==0: print(m,'det 0'); continue
    logD=math.log(D); had=sum(0.5*math.log(sum(x*x for x in r)) for r in rows)
    small=0.0; parts=[]
    for p in primes(61):
        e=vp(D,p)
        if e: small+=e*math.log(p); parts.append(f'{p}^{e}')
    print(f'm={m}: log|det|={logD:.0f} Hadamard={had:.0f} | primes<=61 account for {small:.0f} ({100*small/logD:.0f}% of the determinant)')
    print('     ', ' '.join(parts))
