import numpy as np, math, scipy.linalg as la
from fixedw import build
for N,w in [(2310,0.006),(30030,0.0006),(510510,0.0006)]:
    D,L,Q,G,U,ph=build(N,w); Dn=D.astype(int); m=len(D)
    Qn=Q/G[0,0]                                   # bumps do not overlap at these widths
    k=len([p for p in range(2,18) if N%p==0 and all(p%q for q in range(2,p))])
    layer=np.array([sum(1 for p in [2,3,5,7,11,13,17] if d%p==0) for d in Dn])
    R=np.zeros((m,m)); idx={d:i for i,d in enumerate(Dn)}
    for i,d in enumerate(Dn): R[i,idx[N//d]]=1              # the mirror d -> N/d
    print(f'N={N}: mirror commutes with the test: {np.allclose(R@Qn,Qn@R)} | whole {la.eigvalsh(Qn)[0]:+.3f}')
    for par,s in [('whole',None),('mirror-even',1),('mirror-odd',-1)]:
        if s is None: B=np.eye(m)
        else:
            vals,vecs=la.eigh(R); B=vecs[:,np.isclose(vals,s)]
        # blocks = layers {j, k-j} (a triangle and its upside-down partner share a block)
        blocks=sorted(set(min(j,k-j) for j in range(k+1)))
        Qb=B.T@Qn@B; Bd=np.zeros_like(Qb); mins=[]
        for b in blocks:
            sel=np.where(np.minimum(layer,k-layer)==b)[0]
            P=la.orth(B[sel,:].T) if s is not None else np.eye(m)[:,sel]
            if s is None: P=np.eye(m)[:,sel]
            if P.shape[1]==0: continue
            Pr=P@P.T; Bd+=Pr@Qb@Pr; mins.append(la.eigvalsh(P.T@Qb@P)[0])
        off=np.linalg.norm(Qb-Bd,2)
        print(f'   {par:<12} lowest {la.eigvalsh(Qb)[0]:+.3f} | weakest layer-block {min(mins):+.3f} | links {off:.3f} | blocks beat links: {min(mins)>off}')
