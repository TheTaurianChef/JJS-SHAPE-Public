# Thorium numbers in the coincidence engine; magic numbers vs p^3+1 as a quantum formula (Jason Viera Sr. & Claude, 24 Dec 2026)
import numpy as np
from sympy import isprime, integer_nthroot
M=lambda n:(n+1)*(n*n+2*n+6)//3
print('quantum shell closures (n>=3):',[M(n) for n in range(3,9)],' + low ones 2, 8, 20')
hits=[]
for n in range(3,100001):
    v=M(n)-1; r,ex=integer_nthroot(v,3)
    if ex and isprime(r): hits.append((n,r,M(n)))
print('magic = p^3+1 (p prime), n up to 100,000:',hits)
# chance: p^3+1 for p = 2,3,5,7 vs magic numbers; null = 4 numbers log-uniform in the same windows
magic=np.array([2,8,20,28,50,82,126,184])
win=[(5,15),(15,50),(50,200),(200,600)]
rng=np.random.default_rng(3); N=200000
X=np.stack([np.round(np.exp(rng.uniform(np.log(a),np.log(b),N))) for a,b in win],1)
k=np.isin(X,magic).sum(1); print('chance of >= 2 magic among 4 random cubics-sized numbers:',np.mean(k>=2))
fam=1-(1-np.mean(k>=2))**4; print('allowing 4 formula families we would also have liked (p^3+-1, p^2+-1):',round(fam,3))
# 142 vs 1/7: 3-digit leading digits of 1/n in [100,199]
t=sorted({int(str(1/n)[2:5]) for n in range(2,21) if 100<=int(str(1/n)[2:5])<=199}); print('1/n leading digits in 100-199:',t,'-> chance',len(t)/100)
# digit roots: 232 and 142 both 7 (any equal digit root ~ 1/9)
dr=lambda x:1+(x-1)%9; a=rng.integers(100,300,N); b=rng.integers(100,300,N); print('two random numbers share a digit root:',np.mean(dr(a)==dr(b)))
