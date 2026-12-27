import numpy as np, json, time
from math import gcd
C=10000; t0=time.time()
phi=np.arange(C+1); 
for p in range(2,C+1):
    if phi[p]==p:
        phi[p::p]-=phi[p::p]//p
def kloost(c):
    if c==1: return 1.0
    x=np.array([v for v in range(1,c) if gcd(v,c)==1],dtype=np.int64)
    e=int(phi[c])-1; r=np.ones_like(x); b=x.copy()
    while e:
        if e&1: r=(r*b)%c
        b=(b*b)%c; e>>=1
    return float(np.cos(2*np.pi*(x+r)/c).sum())
S=np.zeros(C+1)
for c in range(1,C+1): S[c]=kloost(c)
print('kloosterman done %.0fs'%(time.time()-t0),flush=True)
weil_ok=all(abs(S[c])<=2*np.sqrt(c)*sum(1 for d in range(1,c+1) if c%d==0)+1e-6 for c in range(1,2001))
res=dict(weil_bound_holds_c_le_2000=bool(weil_ok),levels={})
for q in (1,2,3,5,6,7,10):
    cs=np.arange(q,C+1,q); K=np.cumsum(S[cs]/cs)
    X=[];Mx=[]
    lo=max(q,16)
    while lo*2<=C:
        k=(cs>=lo)&(cs<2*lo); X.append(2*lo); Mx.append(np.abs(K[k]).max()); lo*=2
    sl=np.polyfit(np.log(X),np.log(np.array(Mx)+1e-9),1)[0]
    res['levels'][q]=dict(terms=int(len(cs)),final_K=float(K[-1]),max_abs_K=float(np.abs(K).max()),fitted_2t=float(sl),implied_lowest_note=float(0.25-max(sl,0)**2/4))
    print(q,res['levels'][q],flush=True)
json.dump(res,open('experiments/drum.json','w'),indent=1); np.save('experiments/drum_S.npy',S)
