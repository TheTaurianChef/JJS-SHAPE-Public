import numpy as np, math, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sympy import sieve
N=10**8; P=np.array(list(sieve.primerange(3,N+3)),dtype=np.int64)
isp=np.zeros(N+3,bool); isp[P]=True
tw=P[(P<=N)&isp[np.minimum(P+2,N+2)]]
w=np.log(tw)*np.log(tw+2.0)
C2=0.6601618158468696
cum=np.cumsum(w)
checks={}
for x in [10**4,10**5,10**6,10**7,10**8]:
    v=cum[np.searchsorted(tw,x,side="right")-1]; checks[x]=v/(2*C2*x); print("psi2(%g)/(2 C2 x) = %.5f"%(x,checks[x]))
eps=np.array([1,0.5,0.2,0.1,0.05,0.02,0.01,0.005,0.002,0.001])
rows=[]
for e in eps:
    s=1+e; head=float(np.sum(w*tw**(-s)))            # exact over n <= N
    tail=2*C2*N**(1-s)/(s-1)                          # forecast beyond N
    rows.append((e,head,tail,(s-1)*(head+tail),head/(head+tail)))
    print("s = 1 + %-6g (s-1)D = %.4f   from data %.1f%%"%(e,(s-1)*(head+tail),100*head/(head+tail)))
fig,ax=plt.subplots(1,2,figsize=(12,4.6))
r=np.array(rows)
ax[0].semilogx(r[:,0],r[:,1]*r[:,0],"o-",color="#2e86ab",label="from real twins up to 10⁸")
ax[0].semilogx(r[:,0],r[:,3],"o-",color="#d1495b",label="data + forecast tail")
ax[0].axhline(2*C2,color="0.4",ls="--",lw=1,label="Hardy–Littlewood 2C₂ = 1.320")
ax[0].invert_xaxis(); ax[0].set_xlabel("s − 1 (towards the wall at s = 1 →)"); ax[0].set_ylabel("(s − 1) · D(s)"); ax[0].legend()
ax[0].set_title("The twin series near s = 1")
ax[1].semilogx(r[:,0],100*r[:,4],"o-",color="#2e86ab"); ax[1].invert_xaxis()
ax[1].set_xlabel("s − 1"); ax[1].set_ylabel("% of D(s) that comes from real data"); ax[1].set_ylim(0,100)
ax[1].set_title("Near the wall, almost all of it is beyond any computation")
plt.tight_layout(); plt.savefig("../jjs-shape-public/docs/cubewheels/twin_dirichlet.png",dpi=130)
json.dump(dict(checks=checks,rows=rows),open("experiments/twindirichlet.json","w"),indent=1)
