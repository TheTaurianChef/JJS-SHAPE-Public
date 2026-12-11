import numpy as np, math, scipy.linalg as la
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def rstat(E):
    E=np.sort(E); s=np.diff(E); s=s[s>1e-9]; r=np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]); return r.mean()
for k in [7,8,9,10]:
    P=[2,3,5,7,11,13,17,19,23,29][:k]; N=math.prod(P)
    D=[1]
    for p in P: D=D+[d*p for d in D]
    D=np.array(sorted(D)); idx={d:i for i,d in enumerate(D)}; m=len(D)
    X=np.diag(np.log(D)-0.5*math.log(N))                     # position, centred on the mirror point sqrt(N)
    A=np.zeros((m,m))                                         # momentum: hop along each prime edge (central difference)
    for i,d in enumerate(D):
        for p in P:
            if d%p and d*p in idx: j=idx[d*p]; A[i,j]+= 1/(2*math.log(p)); A[j,i]-= 1/(2*math.log(p))
    Pm=1j*A
    H=0.5*(X@Pm+Pm@X)                                         # Berry-Keating energy: position x momentum
    R=np.zeros((m,m))
    for i,d in enumerate(D): R[i,idx[N//d]]=1
    E=la.eigvalsh(H)
    comm=np.abs(H@R-R@H).max()
    Ep=np.sort(E[E>1e-9])
    # spacing statistics inside each mirror sector
    vals,vecs=la.eigh(R); rs=[]
    for s in (1,-1):
        V=vecs[:,np.isclose(vals,s)]; Es=la.eigvalsh(V.conj().T@H@V); Es=Es[Es>1e-9]
        mid=Es[len(Es)//5: 4*len(Es)//5]; rs.append(rstat(mid))
    sc=Z[0]/Ep[0] if len(Ep) else 0
    print(f'{k} primes ({m} states): mirror symmetry exact {comm<1e-12} | positive energy levels {len(Ep)}, largest {Ep.max():.2f} | first five {np.round(Ep[:5],3)} | spacing ratio by sector {rs[0]:.3f}, {rs[1]:.3f}',flush=True)
z=np.sort(Z[:400]); print('zeta zeros: spacing ratio', round(rstat(z),3), '| reference values: random/no repulsion 0.386, GUE (nucleus-like) 0.603')
