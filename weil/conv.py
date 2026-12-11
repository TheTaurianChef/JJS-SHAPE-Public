import numpy as np, math, scipy.linalg as la, time
import fixedw, fixedw_fine, fixedw_xfine
N=30030; w=0.5/math.log(N); D0=[d for d in range(1,N+1) if N%d==0]
for pw in [0.5,1.0]:
    for name,mod in [('x1',fixedw),('x4',fixedw_fine),('x16',fixedw_xfine)]:
        t=time.time(); mod.POW=pw; D,L,Q,G,U,ph=mod.build(N,w,D0); m=len(D); idx={int(d):i for i,d in enumerate(D)}
        R=np.zeros((m,m))
        for i,d in enumerate(D.astype(int)): R[i,idx[N//d]]=1
        vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
        print(f'cos^{pw} grid {name}: even-half margin {mod.smallest(Q,G,E)[0]:+.5e}  diag Q {Q[0,0]/G[0,0]:+.6f} ({time.time()-t:.0f}s)',flush=True)
