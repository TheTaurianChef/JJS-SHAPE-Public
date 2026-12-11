import numpy as np, math, scipy.linalg as la
import fastbuild as fb
def ground(N,prof):
    w=0.5/math.log(N); P=[p for p in [2,3,5,7,11,13,17,19,23] if N%p==0]; D0=[1]
    for p in P: D0=D0+[d*p for d in D0]
    D,L,Q,G,U,ph=fb.build(D0,w,prof)
    gv,gV=la.eigh(G); k=gv>1e-9*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.T@Q@S); c=S@V[:,0]; c/=np.abs(c).max()
    return D,L,c,P
for name,pr in [('cos^2',fb.cos2),('plateau 0.9',fb.plateau(0.9))]:
    for N in [510510,9699690,223092870]:
        D,L,c,P=ground(N,pr); n=len(D); x=(L-L.mean())/(L.max()-L.min())*2      # position, scaled to [-1,1]
        Di=np.round(D).astype(int); mu=np.array([(-1)**sum(d%p==0 for p in P) for d in Di])
        omega=np.array([sum(d%p==0 for p in P) for d in Di])
        def r2(Xm):
            coef,*_=np.linalg.lstsq(Xm,c,rcond=None); return 1-np.sum((c-Xm@coef)**2)/np.sum((c-c.mean())**2)
        smooth=r2(np.vstack([np.cos(k*np.pi*(x+1)/2) for k in range(0,9)]).T)       # smooth envelope in position, 9 terms
        smooth_mu=r2(np.vstack([np.cos(k*np.pi*(x+1)/2) for k in range(0,9)]+[mu*np.cos(k*np.pi*(x+1)/2) for k in range(0,9)]).T)
        layers=r2(np.vstack([(omega==j).astype(float) for j in range(len(P)+1)]).T)
        print(f'{name:<12} N={N:>11,}: smooth curve in position explains {smooth:.1%} | + Mobius sign {smooth_mu:.1%} | layer number alone {layers:.1%} | sign changes along the line {int(np.sum(np.diff(np.sign(c[np.argsort(L)]))!=0))} of {n-1}',flush=True)
print()
for name,pr in [('cos^2',fb.cos2),('plateau 0.9',fb.plateau(0.9))]:
    for N in [510510,9699690,223092870]:
        D,L,c,P=ground(N,pr); w=0.5/math.log(N); n=len(D)
        dl=np.abs(L[:,None]-L[None,:]); np.fill_diagonal(dl,np.inf)
        crowd=(dl<2*w).sum(1).astype(float)                 # how many bumps overlap this one
        near=dl.min(1)
        x=(L-L.mean())/(L.max()-L.min())*2
        base=np.vstack([np.cos(k*np.pi*(x+1)/2) for k in range(0,9)]).T
        def r2(Xm):
            coef,*_=np.linalg.lstsq(Xm,c,rcond=None); return 1-np.sum((c-Xm@coef)**2)/np.sum((c-c.mean())**2)
        both=r2(np.hstack([base,np.vstack([crowd,crowd**2,np.log(near),np.log(near)**2]).T]))
        cc=np.corrcoef(c,crowd)[0,1]
        print(f'{name:<12} N={N:>11,}: all weights positive: {bool((c>0).all())} | correlation of weight with crowding {cc:+.2f} | smooth curve + crowding explains {both:.1%} | weight range {c.min():.3f}..{c.max():.3f}',flush=True)
