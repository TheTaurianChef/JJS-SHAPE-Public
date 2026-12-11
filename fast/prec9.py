import numpy as np, math, scipy.linalg as la
import fastbuild as fb
N=223092870; w=0.5/math.log(N); P=[2,3,5,7,11,13,17,19,23]; D0=[1]
for p in P: D0=D0+[d*p for d in D0]
for km in [16001,64001]:
    D,L,Q,G,U,ph=fb.build(D0,w,fb.plateau(0.9),km=km); m=len(D); idx={int(round(d)):i for i,d in enumerate(D)}
    R=np.zeros((m,m))
    for i,d in enumerate(D): R[i,idx[N//int(round(d))]]=1
    vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
    print(km, f'{fb.smallest(Q,G,E):+.5e}',flush=True)
