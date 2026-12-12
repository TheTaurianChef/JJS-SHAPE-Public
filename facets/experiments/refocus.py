import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np
sys.path.insert(0,_os.path.join(_HERE,'..')); import zside as Zs, design as D
w=1.0; B=np.pi
def gaps_design(n,g,rng,tries=300):
    best=None
    for _ in range(tries):
        x=np.concatenate([[0],np.cumsum(rng.uniform(0.85*g,1.15*g,n-1))]); s=D.alias(x,w)
        if best is None or s<best[0]: best=(s,x)
    return best[1]
rng=np.random.default_rng(31)
print("facet centred on the planted zero; bumps = zero count + 1; mean gap g sets the reach L")
for j in (300,600,900,1200):
    T=Zs.Z[j]; n=int(round(D.count_in_window(T,w)))+1
    row=[]
    for g in (2.3,4,8,16,32):
        x=gaps_design(n,g,rng); f=[(x,T)]; S=Zs.whiten(Zs.gram(f,w)); r=Zs.room(f,w,S=S)
        dc=Zs.delta_crit(f,w,j,hi=0.3) if r>1e-6 else None
        row.append(f"L={x[-1]:5.1f}: room {r:.2f}, heard at δ {('-' if dc is None else f'{dc:.4f}')}")
    print(f"zero #{j+1} (height {T:.0f}, {n} bumps):\n   "+"\n   ".join(row),flush=True)
