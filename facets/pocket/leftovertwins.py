import json, math
from cypari2 import Pari
pari=Pari(); pari.allocatemem(2*10**9)
LIM=3*10**5
P=[int(x) for x in pari.primes(pari.primepi(LIM+200))]
TOP=2*10**6
import numpy as np
s=np.ones(TOP+600,bool); s[:2]=False
for i in range(2,int((TOP+600)**.5)+1):
    if s[i]: s[i*i::i]=False
mid=np.zeros(TOP+600,bool); mid[1:-1]=s[:-2]&s[2:]
cum=np.cumsum(mid)
def expected(m):
    # density of twin middles among numbers with the same residue mod 6, in a window of +-20% around m
    lo=max(5,int(0.8*m)); hi=min(TOP+599,int(1.2*m)+1)
    idx=np.arange(lo,hi+1); idx=idx[idx%6==m%6]
    return float(mid[idx].mean()) if len(idx) else 0.0
res={k:dict(n=0,hits=0,expected=0.0) for k in ("A_S_over_p","B_S_over_q","C_S")}
for i in range(2,len(P)-1):
    a,c,b=P[i-1],P[i],P[i+1]
    if c>LIM: break
    N=a*c*b+1
    while N%2==0: N//=2
    F=pari.factor(N); ps=[int(x) for x in F[0]]; es=[int(x) for x in F[1]]
    q=ps[-1]; S=sum(p*e for p,e in zip(ps[:-1],es[:-1]))
    if S==0: continue
    for k,v in (("A_S_over_p",S/c),("B_S_over_q",S/q),("C_S",S)):
        m=int(round(v))
        if m<10 or m>TOP: continue
        r=res[k]; r["n"]+=1; r["hits"]+=int(mid[m]); r["expected"]+=expected(m)
for k,r in res.items():
    if r["n"]:
        r["z"]=(r["hits"]-r["expected"])/math.sqrt(max(r["expected"],1e-9)); r["ratio"]=r["hits"]/max(r["expected"],1e-9)
print(json.dumps(res,indent=1)); json.dump(res,open("experiments/leftovertwins_fair.json","w"),indent=1)
