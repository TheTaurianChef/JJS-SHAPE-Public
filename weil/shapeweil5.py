import numpy as np, math, scipy.linalg as la, sys, time
from weil import lam_mangoldt
EG=0.5772156649015329
def run(N,w,check=False):
    T0=time.time()
    D=np.array([d for d in range(1,N+1) if N%d==0]); L=np.log(D); m=len(D)
    gap=np.min(np.diff(np.sort(L)))
    sg=np.linspace(0,2*w,4001)
    def Kx(s):
        v=np.linspace(-w,w-s,4001); return np.trapezoid(np.cos(np.pi*v/(2*w))**2*np.cos(np.pi*(v+s)/(2*w))**2,v)
    Ktab=np.array([Kx(s) for s in sg]); K0=Ktab[0]
    def K(s):
        s=np.abs(np.asarray(s,float)); o=np.interp(s,sg,Ktab); o[s>=2*w]=0; return o
    U=np.linspace(-w,w,4001); ph=np.cos(np.pi*U/(2*w))**2
    A=np.trapezoid(ph*np.exp(-U/2),U); B=np.trapezoid(ph*np.exp(U/2),U)
    Lam=lam_mangoldt(N+1); ns=np.nonzero(Lam)[0]; ls=np.log(ns); cw=2*Lam[ns]/np.sqrt(ns)
    dl=L[:,None]-L[None,:]; ax=np.round(np.abs(dl),12)
    ud,inv=np.unique(ax,return_inverse=True)
    # archimedean term, closed form: -gamma g(0) + 2 int_0^inf (g(0)e^{-2u} - g(u)e^{-u/2})/(1-e^{-2u}) du
    arch=np.zeros(len(ud)); prime=np.zeros(len(ud))
    for i,x in enumerate(ud):
        if x==0:
            u=np.linspace(1e-7,2*w,200001); f=(K0*np.exp(-2*u)-K(u)*np.exp(-u/2))/(1-np.exp(-2*u))
            tail=-0.5*K0*math.log(1-math.exp(-4*w))      # int_{2w}^inf K0 e^{-2u}/(1-e^{-2u}) du
            arch[i]=-EG*K0+2*(np.trapezoid(f,u)+tail)
            sel=np.abs(ls)<2*w+1e-12
            prime[i]=-np.sum(cw*K(ls))
        else:
            u=np.linspace(max(x-2*w,1e-9),x+2*w,4001)
            arch[i]=-np.trapezoid(K(u-x)*np.exp(-u/2)/(1-np.exp(-2*u)),u)
            j0,j1=np.searchsorted(ls,x-2*w),np.searchsorted(ls,x+2*w)
            prime[i]=-0.5*np.sum(cw[j0:j1]*K(ls[j0:j1]-x))
    pole=A*B*(np.outer(D**-0.5,D**0.5)+np.outer(D**0.5,D**-0.5))
    Kdl=K(dl.ravel()).reshape(m,m)
    Q=pole+arch[inv].reshape(m,m)-math.log(math.pi)*Kdl+prime[inv].reshape(m,m)
    msg=''
    if check:
        Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy')); Fz=np.array([np.trapezoid(ph*np.exp(1j*g*U),U) for g in Z])
        msg=f' check diag {Q[0,0]:.5f} vs zeros {2*np.sum(np.abs(Fz)**2):.5f};'
    a=D**-0.5; b=D**0.5
    Cmat=np.vstack([a,b]).T
    Nsp=la.null_space(Cmat.T)            # combinations with zero pole contribution
    Qr=Nsp.T@Q@Nsp; Gr=Nsp.T@Kdl@Nsp
    evr=la.eigh(Qr,Gr,eigvals_only=True)
    print(f'   pole switched off: smallest eigenvalue {evr[0]:.4f}')
    ev,V=la.eigh(Q,Kdl)
    allp=np.ones(m); rq=allp@Q@allp/(allp@Kdl@allp)
    print(f'N={N} w={w}: {m} sub-polygons, gap {gap:.5f} > 2w: {gap>2*w};{msg} smallest {ev[0]:.4f}, all-together {rq:.4f}, all one sign {bool(np.all(V[:,0]>0) or np.all(V[:,0]<0))} ({time.time()-T0:.0f}s)',flush=True)
if __name__=='__main__':
  w=float(sys.argv[1])
  for N in [int(a) for a in sys.argv[2:]]: run(N,w,check=False)
