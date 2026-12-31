import numpy as np, json
from sympy import sieve
N=10**6; isp=np.zeros(N+100,bool); isp[list(sieve.primerange(2,N+100))]=True
t=[p for p in range(5,N) if isp[p] and isp[p+2]]
ds=lambda n: sum(map(int,str(n)))
cs=np.cumsum(np.where(isp,0,np.arange(len(isp))))
rows=[]
for a,b in zip(t,t[1:]):
    S=int(cs[b-1]-cs[a]); rows.append((a,b,S,ds(S-1)))
A=[r for r in rows if r[3]==r[0]]; B=[r for r in rows if r[3]==r[1]-r[0]]; C=[r for r in rows if (r[2]-1)%28==0]
rng=np.random.default_rng(0); gaps=np.array([r[1]-r[0] for r in rows]); dsum=np.array([r[3] for r in rows])
base=np.mean([np.mean(dsum==rng.permutation(gaps)) for _ in range(200)])
print("pairs:",len(rows))
print("first 8:",[(r[0],r[1],r[2]-1,r[3]) for r in rows[:8]])
print("A digit sum = t:",len(A),[r[0] for r in A][:10])
print("B digit sum = gap: %d (%.4f), shuffled baseline %.4f"%(len(B),len(B)/len(rows),base))
print("C S-1 divisible by 28: %d (%.4f), chance 1/28 = %.4f"%(len(C),len(C)/len(rows),1/28))
first=rows[:20]; anyhit=sum(1 for r in first if r[3]==r[0] or r[3]==r[1]-r[0] or (r[2]-1)%28==0)
print("first 20 pairs with ANY of the three:",anyhit)
json.dump(dict(pairs=len(rows),A=A,B_rate=len(B)/len(rows),B_base=base,C_rate=len(C)/len(rows),first=rows[:20]),open("experiments/compsum.json","w"),indent=1,default=int)
