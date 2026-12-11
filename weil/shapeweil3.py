import numpy as np, math, scipy.special as sp, scipy.linalg as la, sys, time
from weil import lam_mangoldt
import sys
w=float(sys.argv[1])
U=np.linspace(-w,w,2001); du=U[1]-U[0]; phi=np.cos(np.pi*U/(2*w))**2
wts=np.full(len(U),du); wts[0]=wts[-1]=du/2
sg=np.linspace(0,2*w,4001)
def Kexact(s):
    v=np.linspace(-w,w-s,2001); return np.trapezoid(np.cos(np.pi*v/(2*w))**2*np.cos(np.pi*(v+s)/(2*w))**2,v)
Ktab=np.array([Kexact(s) for s in sg])
def K(s):
    s=np.abs(np.asarray(s,dtype=float)); out=np.interp(s,sg,Ktab); out[s>=2*w]=0; return out
A=np.sum(wts*phi*np.exp(-U/2)); B=np.sum(wts*phi*np.exp(U/2))
t=np.arange(0.01,float(sys.argv[2]),0.02)
tc=t[::10]; Phc=np.array([np.sum(wts*phi*np.exp(1j*tt*U)) for tt in tc])
P2=np.abs(np.interp(t,tc,Phc.real)+1j*np.interp(t,tc,Phc.imag))**2
wg=P2*np.real(sp.psi(0.25+0.5j*t))*0.02/math.pi
def run(N):
    T0=time.time()
    D=np.array([d for d in range(1,N+1) if N%d==0]); L=np.log(D); m=len(D)
    Lam=lam_mangoldt(N+1); ns=np.nonzero(Lam)[0]; ls=np.log(ns); cw=2*Lam[ns]/np.sqrt(ns)
    dl=L[:,None]-L[None,:]
    pole=A*B*(np.outer(D**-0.5,D**0.5)+np.outer(D**0.5,D**-0.5))
    ud,inv=np.unique(np.round(np.abs(dl),12),return_inverse=True)
    gam_u=np.array([np.sum(wg*np.cos(t*x)) for x in ud]); gam=gam_u[inv].reshape(m,m)
    Kdl=K(dl.ravel()).reshape(m,m)
    prime_u=np.array([-(1.0 if x==0 else 0.5)*np.sum(cw*K(ls-x)) for x in ud]); prime=prime_u[inv].reshape(m,m)
    Q=pole+gam-math.log(math.pi)*Kdl+prime
    G=Kdl
    Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy')); Fz=np.array([np.sum(wts*phi*np.exp(1j*g*U)) for g in Z]); zc=2*np.sum(np.abs(Fz)**2)
    print(f'   check: diagonal {Q[0,0]:.5f} vs zeros {zc:.5f}; overlap-free: {np.min(np.diff(np.sort(L)))>2*w}')
    ev,V=la.eigh(Q,G)
    allplus=np.ones(m); rq=allplus@Q@allplus/(allplus@G@allplus)
    print(f'N={N}: {m} sub-polygons, smallest eigenvalue {ev[0]:.4f}, all-together direction {rq:.4f}, signs all equal: {bool(np.all(V[:,0]>0) or np.all(V[:,0]<0))}  ({time.time()-T0:.0f}s)',flush=True)
for N in [6,30,210,2310,30030]: run(N)
