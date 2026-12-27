import numpy as np, json
from scipy.stats import chisquare
M=6**6; s=np.ones(M,bool); s[:2]=False
for i in range(2,int(M**.5)+1):
    if s[i]: s[i*i::i]=False
n=np.arange(M); F=np.array([(n//6**k)%6 for k in range(6)]).T   # F[:,0] = last face
pr=np.flatnonzero(s); Fp=F[pr]
res={}
big=pr>3; res['last face of primes>3']={int(v):int(c) for v,c in zip(*np.unique(Fp[big,0],return_counts=True))}
fs=F.sum(1); alt=(F*np.array([(-1)**k for k in range(6)])).sum(1)
res['face sum == n mod 5 (all n)']=bool(np.all(fs%5==n%5)); res['alt sum == n mod 7 (all n)']=bool(np.all(alt%7==n%7))
res['primes>5 with face sum 0 mod 5']=int(np.sum(fs[pr[pr>5]]%5==0)); res['primes>7 with alt sum 0 mod 7']=int(np.sum(alt[pr[pr>7]]%7==0))
res['face-sum mod 5 of primes>5']={int(v):int(c) for v,c in zip(*np.unique(fs[pr[pr>5]]%5,return_counts=True))}
res['other faces chi-square p (faces 2..5, primes > 36)']=[float(chisquare(np.bincount(F[pr[pr>36],k],minlength=6)).pvalue) for k in range(1,5)]
res['primes in dial']=len(pr)
for k,v in res.items(): print(k,':',v)
json.dump(res,open('experiments/faces.json','w'),indent=1)
