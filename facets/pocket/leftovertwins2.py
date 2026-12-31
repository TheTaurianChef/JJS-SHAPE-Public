import json, math, numpy as np
from cypari2 import Pari
pari=Pari(); pari.allocatemem(2*10**9)
TOP=2*10**7
s=np.ones(TOP+10**6,bool); s[:2]=False
for i in range(2,int(len(s)**.5)+1):
    if s[i]: s[i*i::i]=False
mid=np.zeros(len(s),bool); mid[1:-1]=s[:-2]&s[2:]
def expected(m):
    lo=max(5,int(0.8*m)); hi=min(len(s)-2,int(1.2*m)+1)
    idx=np.arange(lo,hi+1); idx=idx[idx%6==m%6]; return float(mid[idx].mean())
def oddpart(n):
    while n%2==0: n//=2
    return n
res={k:dict(n=0,hits=0,expected=0.0) for k in ("by_factors_of_Nq","by_q_neighbours")}
seeds=0
for c in [int(x) for x in pari.primes(pari.primepi(3000))][2:]:
    a=int(pari.precprime(c-1)); b=int(pari.nextprime(c+1))
    F=pari.factor(oddpart(a*c*b+1)); ps=[int(x) for x in F[0]]; es=[int(x) for x in F[1]]
    q=ps[-1]; S=sum(p*e for p,e in zip(ps[:-1],es[:-1]))
    if S==0: continue
    qm=int(pari.precprime(q-1)); qp=int(pari.nextprime(q+1))
    G=pari.factor(oddpart(qm*q*qp+1)); rs=[int(x) for x in G[0]]
    seeds+=1
    for key,divs in (("by_factors_of_Nq",rs),("by_q_neighbours",[qm,qp])):
        for r in divs:
            m=int(round(S/r))
            if m<10 or m>TOP: continue
            R=res[key]; R["n"]+=1; R["hits"]+=int(mid[m]); R["expected"]+=expected(m)
for R in res.values():
    if R["n"]: R["ratio"]=R["hits"]/R["expected"]; R["z"]=(R["hits"]-R["expected"])/math.sqrt(R["expected"])
res["seeds"]=seeds
print(json.dumps(res,indent=1)); json.dump(res,open("experiments/leftovertwins2.json","w"),indent=1)
