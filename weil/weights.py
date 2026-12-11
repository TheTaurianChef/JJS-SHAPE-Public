import numpy as np, math, scipy.linalg as la
from fixedw import build
for X,N,w in [(210,30,0.002),(210,210,0.002),(500,210,0.0009)]:
    D_,L,Q,G,U,ph=build(X,w,list(range(1,X+1))); Qn=Q/G[0,0]; ints=D_.astype(int)
    key=np.array([math.gcd(n,N) for n in ints]); cl=sorted(set(key)); I=[np.where(key==c)[0] for c in cl]; k=len(cl)
    mob=lambda c: 0 if any(c%(p*p)==0 for p in [2,3,5,7]) else (-1)**sum(c%p==0 for p in [2,3,5,7])
    s=np.array([mob(c) for c in key],float)
    Qm=np.diag(s)@Qn@np.diag(s)                    # Moebius sign on each block
    lam=lambda A: la.eigvalsh(A)[0]
    def blocktest(A):
        Bd=np.zeros_like(A); mins=[]
        for ix in I: Bd[np.ix_(ix,ix)]=A[np.ix_(ix,ix)]; mins.append(lam(A[np.ix_(ix,ix)]))
        return min(mins),np.linalg.norm(A-Bd,2)
    print(f'window 1..{X}, shape {N}: whole {lam(Qn):+.3f}')
    print('   plain blocks      : weakest block %.3f vs links %.3f'%blocktest(Qn))
    print('   Moebius-weighted  : weakest block %.3f vs links %.3f | whole %+.3f'%(*blocktest(Qm),lam(Qm)))
    # best positive weights: block-Gershgorin matrix M (M_cc = block min, M_cc' = -|link c,c'|)
    M=np.zeros((k,k))
    for a in range(k):
        M[a,a]=lam(Qn[np.ix_(I[a],I[a])])
        for b in range(k):
            if a!=b: M[a,b]=-np.linalg.norm(Qn[np.ix_(I[a],I[b])],2)
    print(f'   best block weights: smallest eigenvalue of the block-balance matrix {lam(M):+.3f} (positive would prove the window positive)')
