import numpy as np, math, scipy.linalg as la, sys
import fixedw, fixedw_fine
N=510510; w=0.5/math.log(N); D0=[d for d in range(1,N+1) if N%d==0]
for pw in [0.5,1.0]:
    out=[]
    for mod in (fixedw,fixedw_fine):
        mod.POW=pw; D,L,Q,G,U,ph=mod.build(N,w,D0); m=len(D); idx={int(d):i for i,d in enumerate(D)}
        R=np.zeros((m,m))
        for i,d in enumerate(D.astype(int)): R[i,idx[N//d]]=1
        vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
        out.append(mod.smallest(Q,G,E)[0])
    print(f'cos^{pw}: normal grid {out[0]:+.3e} | 4x finer grid {out[1]:+.3e}',flush=True)
