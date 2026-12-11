import numpy as np, math, scipy.linalg as la
import fastbuild as fb
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def ground(N,prof):
    w=0.5/math.log(N); P=[p for p in range(2,40) if N%p==0 and all(p%q for q in range(2,p))]; D0=[1]
    for p in P: D0=D0+[d*p for d in D0]
    D,L,Q,G,U,ph=fb.build(D0,w,prof); m=len(D); idx={int(round(d)):i for i,d in enumerate(D)}
    R=np.zeros((m,m))
    for i,d in enumerate(D): R[i,idx[N//int(round(d))]]=1
    vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
    Qe=E.T@Q@E; Ge=E.T@G@E; gv,gV=la.eigh(Ge); k=gv>1e-9*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.T@Qe@S); c=E@(S@V[:,0]); c/=np.sqrt(c@G@c)       # normalise ||g|| = 1
    ph_hat=np.array([np.trapezoid(ph*np.exp(1j*g*U),U) for g in Z])
    contrib=2*np.abs(ph_hat*(np.exp(1j*np.outer(Z,L))@c))**2      # each zero's share of Q(g)
    return ev[0],contrib,w,len(D)
for name,pr in [('cos^2',fb.cos2),('plateau 0.9',fb.plateau(0.9))]:
    for N in [30030,510510,9699690,223092870]:
        lam,cz,w,m=ground(N,pr)
        cum=np.cumsum(cz); tot=cz.sum()
        j=int(np.searchsorted(cum,0.01*tot))              # zeros carrying the first 1% of the margin
        top=np.argsort(cz)[::-1][:3]
        print(f'{name:<12} N={N:>11,} ({m} bumps): margin {lam:.3e}, sum over first 1500 zeros {tot:.3e} | first {j} zeros (up to height {Z[j]:.0f}) carry only 1% | biggest shares at zeros near heights {", ".join(f"{Z[t]:.0f}" for t in sorted(top))}',flush=True)
