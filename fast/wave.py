import numpy as np, math, ctypes, scipy.linalg as la, sys
import fastbuild as fb
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def build_mixed(D,w,cls,profiles,km=16001):
    D=np.array(D,float); o=np.argsort(D); D=D[o]; cls=np.array(cls)[o]; L=np.log(D); m=len(D); C=len(profiles)
    sg=np.linspace(0,2*w,km); v0=lambda s: np.linspace(-w,w-s,4001)
    Kt={}
    for a in range(C):
        for b in range(a,C):
            Kt[a,b]=Kt[b,a]=np.ascontiguousarray([np.trapezoid(profiles[a](v0(s)/w)*profiles[b]((v0(s)+s)/w),v0(s)) for s in sg])
    M=int(D.max()/D.min()*math.exp(2*w))+3
    if M not in fb._cache: fb._cache.clear(); fb._cache[M]=fb.primepowers(M)
    ls,lw=fb._cache[M]
    U=np.linspace(-w,w,4001); A=[np.trapezoid(p(U/w)*np.exp(-U/2),U) for p in profiles]; B=[np.trapezoid(p(U/w)*np.exp(U/2),U) for p in profiles]
    Q=np.zeros((m,m)); G=np.zeros((m,m)); dl=L[:,None]-L[None,:]
    for a in range(C):
        for b in range(C):
            I=np.where(cls==a)[0]; J=np.where(cls==b)[0]
            if len(I)==0 or len(J)==0: continue
            x=np.abs(dl[np.ix_(I,J)]); ud,inv=np.unique(np.round(x,12),return_inverse=True)
            arch=np.zeros(len(ud)); prime=np.zeros(len(ud)); kt=Kt[a,b]
            fb.lib.terms(ctypes.c_double(w),fb.ptr(kt),ctypes.c_int(km),fb.ptr(ud),ctypes.c_int(len(ud)),fb.ptr(ls),fb.ptr(lw),ctypes.c_size_t(len(ls)),fb.ptr(arch),fb.ptr(prime))
            Kab=np.where(x>=2*w,0,np.interp(x,sg,kt))
            Q[np.ix_(I,J)]=arch[inv].reshape(x.shape)+prime[inv].reshape(x.shape)-math.log(math.pi)*Kab
            G[np.ix_(I,J)]=Kab
            Q[np.ix_(I,J)]+=A[a]*B[b]*np.outer(D[I]**-0.5,D[J]**0.5)+B[a]*A[b]*np.outer(D[I]**0.5,D[J]**-0.5)
    return D,L,Q,G,cls,U
def badzero(L,cls,profiles,U,w):
    g0=Z[0]; tp=g0+0.1j; Dl=np.subtract.outer(L,L)
    fh=lambda p,t: np.trapezoid(p(U/w)*np.exp(1j*t*U),U)
    def mat(t):
        f=np.array([fh(profiles[c],t) for c in cls]); return np.outer(f,f)*np.cos(t*Dl)
    return 2*np.real(mat(tp))+2*np.real(mat(np.conj(tp)))-2*np.real(mat(g0))
P=[2,3,5,7,11,13,17,19]
def snake_heights(primes,c=12.0):
    h=0; H={}
    for p in primes:
        rise=c-p
        if rise<0: c=c/2+p; rise=c-p
        h+=rise; H[p]=h
    return H
fracs=[0.1,0.3,0.5,0.7,0.9]; profiles=[fb.plateau(a) for a in fracs]
for N in [510510,9699690]:
    w=0.5/math.log(N); Ps=[p for p in P if N%p==0]; H=snake_heights(Ps)
    D0=[1]
    for p in Ps: D0=D0+[d*p for d in D0]
    hd=np.array([sum(H[p] for p in Ps if d%p==0) for d in D0])
    period=max(hd)/3
    wave=np.sin(2*np.pi*hd/period)                       # the snake as a wave: crest -> flat bump, trough -> narrow bump
    cls=np.clip(np.round((wave+1)/2*4),0,4).astype(int)
    for name,cl in [('snake wave (mixed shapes)',cls),('all plateau 0.5 (the average)',np.full(len(D0),2)),('all plateau 0.9 (best uniform)',np.full(len(D0),4))]:
        D,L,Q,G,cc,U=build_mixed(D0,w,cl,profiles)
        F=badzero(L,cc,profiles,U,w)
        print(f'N={N:,} {name:<32}: margin {fb.smallest(Q,G):+.3e} | bad zero {fb.smallest(Q+F,G):+.3f}',flush=True)
