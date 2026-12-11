import numpy as np, math, ctypes, scipy.linalg as la
lib=ctypes.CDLL(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'libcore.so')); P=ctypes.POINTER(ctypes.c_double)
def ptr(a): return a.ctypes.data_as(P)
def primepowers(M):
    s=np.ones(M+1,bool); s[:2]=False
    for i in range(2,int(M**.5)+1):
        if s[i]: s[i*i::i]=False
    ps=np.nonzero(s)[0]; n=[ps.astype(np.float64)]; lam=[np.log(ps.astype(np.float64))]
    for p in ps[ps<=int(M**.5)+1]:
        q=int(p)*int(p); lp=math.log(p)
        while q<=M: n.append(np.array([q],float)); lam.append(np.array([lp])); q*=int(p)
    n=np.concatenate(n); lam=np.concatenate(lam); o=np.argsort(n); n=n[o]; lam=lam[o]
    return np.log(n), lam/np.sqrt(n)
_cache={}
def build(D,w,profile,km=16001):
    D=np.array(sorted(set(float(x) for x in D))); L=np.log(D); m=len(D)
    sg=np.linspace(0,2*w,km)
    def Kx(s):
        v=np.linspace(-w,w-s,4001); return np.trapezoid(profile(v/w)*profile((v+s)/w),v)
    Ktab=np.array([Kx(s) for s in sg])
    K=lambda s:(lambda a:np.where(a>=2*w,0,np.interp(a,sg,Ktab)))(np.abs(np.asarray(s,float)))
    M=int(D.max()/D.min()*math.exp(2*w))+3
    if M not in _cache: _cache.clear(); _cache[M]=primepowers(M)
    ls,lw=_cache[M]
    dl=L[:,None]-L[None,:]; ax=np.round(np.abs(dl),12); ud,inv=np.unique(ax,return_inverse=True)
    arch=np.zeros(len(ud)); prime=np.zeros(len(ud))
    lib.terms(ctypes.c_double(w),ptr(Ktab),ctypes.c_int(km),ptr(ud),ctypes.c_int(len(ud)),ptr(ls),ptr(lw),ctypes.c_size_t(len(ls)),ptr(arch),ptr(prime))
    U=np.linspace(-w,w,4001); ph=profile(U/w)
    A=np.trapezoid(ph*np.exp(-U/2),U); B=np.trapezoid(ph*np.exp(U/2),U)
    pole=A*B*(np.outer(D**-0.5,D**0.5)+np.outer(D**0.5,D**-0.5))
    G=K(dl.ravel()).reshape(m,m)
    Q=pole+arch[inv].reshape(m,m)-math.log(math.pi)*G+prime[inv].reshape(m,m)
    return D,L,Q,G,U,ph
def smallest(Q,G,P=None,tol=1e-9):
    if P is not None: Q=P.T@Q@P; G=P.T@G@P
    gv,gV=la.eigh(G); k=gv>tol*gv.max(); S=gV[:,k]/np.sqrt(gv[k]); return la.eigvalsh(S.T@Q@S)[0]
def plateau(a):
    def f(z):
        z=np.abs(np.asarray(z,float)); out=np.where(z<=a,1.0,np.cos(np.pi*(z-a)/(2*(1-a)))**2); return np.where(z>=1,0.0,out)
    return f
cos2=lambda z: np.clip(np.cos(np.pi*np.asarray(z,float)/2),0,None)**2
