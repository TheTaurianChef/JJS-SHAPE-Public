import numpy as np, json
from sympy import sieve
N=10**7; P=np.array(list(sieve.primerange(2,N+200)))
isp=np.zeros(N+300,bool); isp[P]=True
tw=[p for p in P[2:] if p+2<N and isp[p+2]]
rows=[]
for i,p in enumerate(tw[:-1]):
    a=P[np.searchsorted(P,p)-1]; b=P[np.searchsorted(P,p+2)+1]
    comps=[n for n in range(a-1,b+2) if not isp[n] and (isp[n-1] or isp[n+1])]
    S=int(a)*int(b)+sum(comps); g=tw[i+1]-p
    rows.append((p,S,g,S/g, S/(p*(p+2))))
r=np.array(rows,float); p,S,g,D,ratio=r.T
print("first pairs: p, S, gap, needed divisor D, D/p^2")
for row in rows[:8]: print(row[0],row[1],row[2],round(row[3],1),round(row[3]/row[0]**2,4))
big=p>1e5
print("pairs:",len(rows)," S/(p(p+2)) mean %.5f  spread %.5f"%(ratio[big].mean(),ratio[big].std()))
print("needed D/p^2: median %.3f, 10%%-90%% range %.3f to %.3f"%tuple(np.percentile(D[big]/p[big]**2,[50,10,90])))
# does S know anything about the gap beyond size? residual of S/p^2 vs gap
res=S[big]/p[big]**2-1; c=np.corrcoef(res,g[big])[0,1]
# baseline: residual is just the local prime gaps around the pair; compare with the gap BEFORE the pair (no future info)
prevg=np.array([0]+[tw[i]-tw[i-1] for i in range(1,len(rows))],float)[big]
print("corr(S residual, next-pair gap) = %.4f ; corr(S residual, previous-pair gap) = %.4f"%(c,np.corrcoef(res,prevg)[0,1]))
hl=np.log(p[big])**2/1.3203
print("Hardy-Littlewood forecast log^2 p/1.32: mean abs error %.1f; best constant guess error %.1f; actual mean gap %.1f"%(np.mean(np.abs(g[big]-hl)),np.mean(np.abs(g[big]-np.median(g[big]))),g[big].mean()))
json.dump(dict(first=rows[:20],pairs=len(rows),corr_next=c),open("experiments/gapdivisor.json","w"),indent=1,default=float)
