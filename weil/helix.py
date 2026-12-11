import numpy as np, math, scipy.linalg as la
from weil import lam_mangoldt
EG=0.5772156649015329
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def build_tau(D,w,tau):
    D=np.array(sorted(set(float(x) for x in D))); L=np.log(D); m=len(D)
    sg=np.linspace(0,2*w,4001)
    Ktab=np.array([np.trapezoid(np.cos(np.pi*v/(2*w))**2*np.cos(np.pi*(v+s)/(2*w))**2,v) for s in sg for v in [np.linspace(-w,w-s,4001)]])
    K=lambda s:(lambda a:np.where(a>=2*w,0,np.interp(a,sg,Ktab)))(np.abs(np.asarray(s,float)))
    Lam=lam_mangoldt(int(D.max()/D.min()*math.exp(2*w))+3); ns=np.nonzero(Lam)[0]; ls=np.log(ns); lw=Lam[ns]/np.sqrt(ns)
    xs=np.round(L[:,None]-L[None,:],12); ud,inv=np.unique(xs,return_inverse=True)
    arch=np.zeros(len(ud),complex); prime=np.zeros(len(ud),complex)
    h=lambda u,x: np.exp(1j*tau*u)*K(u-x)
    for i,x in enumerate(ud):
        ax=abs(x); h0=complex(h(np.array(0.),x)); top=ax+2*w
        u=np.linspace(1e-8,top,40001 if ax<2*w else 8001); hs=0.5*(h(u,x)+h(-u,x))
        f=(h0*np.exp(-2*u)-hs*np.exp(-u/2))/(1-np.exp(-2*u))
        arch[i]=-EG*h0+2*(np.trapezoid(f,u)-0.5*h0*math.log(1-math.exp(-2*top)))
        a0,a1=np.searchsorted(ls,x-2*w),np.searchsorted(ls,x+2*w); b0,b1=np.searchsorted(ls,-x-2*w),np.searchsorted(ls,-x+2*w)
        prime[i]=-np.sum(lw[a0:a1]*h(ls[a0:a1],x))-np.sum(lw[b0:b1]*h(-ls[b0:b1],x))
    U=np.linspace(-w,w,4001); ph=np.cos(np.pi*U/(2*w))**2
    a=np.exp((-0.5+1j*tau)*L)*np.trapezoid(ph*np.exp((-0.5+1j*tau)*U),U); b=np.exp((0.5+1j*tau)*L)*np.trapezoid(ph*np.exp((0.5+1j*tau)*U),U)
    pole=np.outer(a,np.conj(b))+np.outer(b,np.conj(a))
    G=K(np.subtract.outer(L,L))
    Q=arch[inv].reshape(m,m)-math.log(math.pi)*G+prime[inv].reshape(m,m)+pole
    return D,L,Q,G,U,ph
def zeros_side(L,U,ph,tau,sign):
    ghat=lambda g: np.trapezoid(ph*np.exp(1j*g*U),U)
    gam=np.concatenate([Z,-Z]); F=np.array([ghat(g+sign*tau) for g in gam])
    E=np.exp(1j*np.outer(L,gam+sign*tau))*F
    return E@E.conj().T
if __name__=='__main__':
    D=[1,2,3,5,6,10,15,30]; w=0.2
    for tau in [0,40]:
        D_,L,Q,G,U,ph=build_tau(D,w,tau)
        for s in [1,-1]:
            print(tau,s,np.abs(Q-zeros_side(L,U,ph,tau,s)).max(),np.abs(Q).max())
