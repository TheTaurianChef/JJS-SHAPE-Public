import numpy as np, math, scipy.linalg as la
import fixedw, fixedw_fine
from plateau import plateau
N=510510; w=0.5/math.log(N); D0=[d for d in range(1,N+1) if N%d==0]
for mod in (fixedw,fixedw_fine):
    mod.PROFILE=plateau(0.7); D,L,Q,G,U,ph=mod.build(N,w,D0); m=len(D); idx={int(d):i for i,d in enumerate(D)}
    R=np.zeros((m,m))
    for i,d in enumerate(D.astype(int)): R[i,idx[N//d]]=1
    vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
    print(mod.__name__, f'{mod.smallest(Q,G,E)[0]:+.4e}',flush=True)
