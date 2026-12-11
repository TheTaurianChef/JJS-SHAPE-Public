import numpy as np, math, scipy.linalg as la
from weil import lam_mangoldt
from fixedw import smallest
EG=0.5772156649015329
def build_chi(D,w,chi,q,odd):
    """Weil matrix for L(s,chi), chi a function on integers (0 if not coprime), conductor q."""
    D=np.array(sorted(set(float(x) for x in D))); L=np.log(D); m=len(D)
    sg=np.linspace(0,2*w,4001)
    Ktab=np.array([np.trapezoid(np.cos(np.pi*v/(2*w))**2*np.cos(np.pi*(v+s)/(2*w))**2,v) for s in sg for v in [np.linspace(-w,w-s,4001)]])
    K=lambda s:(lambda a:np.where(a>=2*w,0,np.interp(a,sg,Ktab)))(np.abs(np.asarray(s,float)))
    Lam=lam_mangoldt(int(D.max()/D.min()*math.exp(2*w))+3); ns=np.nonzero(Lam)[0]; ls=np.log(ns)
    cz=np.array([chi(int(n)) for n in ns],complex); lw=Lam[ns]/np.sqrt(ns)
    kern=(lambda u:np.exp(-1.5*u)) if odd else (lambda u:np.exp(-0.5*u))
    dl=L[:,None]-L[None,:]; xs=np.round(dl,12); ud,inv=np.unique(xs,return_inverse=True)
    arch=np.zeros(len(ud)); prime=np.zeros(len(ud),complex)
    for i,x in enumerate(ud):
        ax=abs(x); h0=float(K(ax)); top=ax+2*w
        u=np.linspace(1e-8,top,40001 if ax<2*w else 4001); hev=0.5*(K(u-ax)+K(u+ax))
        f=(h0*np.exp(-2*u)-hev*kern(u))/(1-np.exp(-2*u))
        arch[i]=-EG*h0+2*(np.trapezoid(f,u)-0.5*h0*math.log(1-math.exp(-2*top)))
        a0,a1=np.searchsorted(ls,x-2*w),np.searchsorted(ls,x+2*w); b0,b1=np.searchsorted(ls,-x-2*w),np.searchsorted(ls,-x+2*w)
        prime[i]=-np.sum(lw[a0:a1]*cz[a0:a1]*K(ls[a0:a1]-x))-np.sum(lw[b0:b1]*np.conj(cz[b0:b1])*K(ls[b0:b1]+x))
    G=K(dl.ravel()).reshape(m,m)
    Q=arch[inv].reshape(m,m)+math.log(q/math.pi)*G+prime[inv].reshape(m,m)
    return D,L,Q,G
if __name__=='__main__':
    import mpmath as mp
    mp.mp.dps=15
    chi4=lambda n:0 if n%2==0 else (1 if n%4==1 else -1)
    Zf=lambda t: mp.re((4/mp.pi)**((0.5+1j*t)/2)*mp.gamma((1.5+1j*t)/2)*mp.dirichlet(0.5+1j*t,[0,1,0,-1]))*mp.exp(mp.pi*t/4)
    ts=np.arange(0.2,120,0.05); v=[Zf(t) for t in ts]
    zs=[float(mp.findroot(Zf,(ts[i],ts[i+1]),solver='anderson')) for i in range(len(ts)-1) if v[i]*v[i+1]<0]
    print('mod-4 zeros found below 120:',len(zs),'first',[round(z,4) for z in zs[:3]])
    w=0.2; D=[1,3,7,9,21,63]
    D,L,Q,G=build_chi(D,w,chi4,4,True)
    U=np.linspace(-w,w,4001); ph=np.cos(np.pi*U/(2*w))**2
    Fz=np.array([np.trapezoid(ph*np.exp(1j*g*U),U) for g in zs])
    Qz=2*np.einsum('k,ijk->ij',np.abs(Fz)**2,np.cos(np.subtract.outer(L,L)[:,:,None]*np.array(zs)))
    print('max |Q - zeros| =',np.abs(Q-Qz).max(),' scale',np.abs(Q).max())
