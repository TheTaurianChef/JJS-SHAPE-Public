import numpy as np, math, scipy.linalg as la
from fixedw import build
P=[2,3,5,7,11,13,17]
def ground(N,w):
    D,L,Q,G,U,ph=build(N,w)
    gv,gV=la.eigh(G); k=gv>1e-9*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.T@Q@S); return D,S@V[:,0],ev[0]
def coeffs(N,w):
    D,c,lam=ground(N,w); ps=[p for p in P if N%p==0]; k=len(ps)
    C=np.zeros(2**k)
    for d,cd in zip(D.astype(int),c):
        m=sum(1<<i for i,p in enumerate(ps) if d%p==0); C[m]=cd
    return C/np.abs(C).max(),k,lam
def Pval(C,k,z):            # z: (n,k) complex
    out=np.zeros(len(z),complex)
    for m in range(2**k):
        if C[m]==0: continue
        t=np.ones(len(z),complex)
        for i in range(k):
            if m>>i&1: t*=z[:,i]
        out+=C[m]*t
    return out
rng=np.random.default_rng(0)
for N,w in [(210,0.0935),(2310,0.0646),(30030,0.0485),(510510,0.05),(510510,0.0029)]:
    C,k,lam=coeffs(N,w); n=20000
    pal=np.allclose(C,C[::-1],atol=1e-8) or np.allclose(C,-C[::-1],atol=1e-8)
    worst=np.inf
    for i in range(k):                     # P = A + B z_i ; root z_i = -A/B with the others strictly inside
        z=rng.uniform(0.3,0.999,(n,k))*np.exp(2j*np.pi*rng.uniform(0,1,(n,k)))
        z0=z.copy(); z0[:,i]=0; z1=z.copy(); z1[:,i]=1
        A=Pval(C,k,z0); B=Pval(C,k,z1)-A
        worst=min(worst,np.min(np.abs(A/B)))
    # same check with the others exactly on the circle
    z=np.exp(2j*np.pi*rng.uniform(0,1,(n,k))); z0=z.copy(); z0[:,0]=0; z1=z.copy(); z1[:,0]=1
    A=Pval(C,k,z0); B=Pval(C,k,z1)-A; r=np.abs(A/B)
    print(f'N={N:>6} w={w}: {k} particles, mirror {pal}; others on circle: root radius {r.min():.6f}..{r.max():.6f}; others inside: smallest root radius {worst:.4f} -> {"vanishes inside, NOT Lee-Yang" if worst<1-1e-9 else "never vanishes inside (Lee-Yang)"}',flush=True)
