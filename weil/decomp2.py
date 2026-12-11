import numpy as np, math
from weil import lam_mangoldt
EG=0.5772156649015329
w=0.0006
sg=np.linspace(0,2*w,4001)
def Kx(s):
    v=np.linspace(-w,w-s,4001); return np.trapezoid(np.cos(np.pi*v/(2*w))**2*np.cos(np.pi*(v+s)/(2*w))**2,v)
Ktab=np.array([Kx(s) for s in sg]); K0=Ktab[0]
def K(s):
    s=np.atleast_1d(np.abs(np.asarray(s,float))); o=np.interp(s,sg,Ktab); o[s>=2*w]=0; return o if o.size>1 else float(o[0])
U=np.linspace(-w,w,4001); ph=np.cos(np.pi*U/(2*w))**2
A=np.trapezoid(ph*np.exp(-U/2),U); B=np.trapezoid(ph*np.exp(U/2),U)
u0=np.linspace(1e-7,2*w,200001)
archdiag=-EG*K0+2*(np.trapezoid((K0*np.exp(-2*u0)-K(u0)*np.exp(-u0/2))/(1-np.exp(-2*u0)),u0)-0.5*K0*math.log(1-math.exp(-4*w)))
print('N        pole  inf-own inf-cross  log-pi  primes(exact) primes(near) | total')
for N in [6,30,210,2310,30030,510510]:
    D=[d for d in range(1,N+1) if N%d==0]; m=len(D); L=np.log(D); norm=m*K0
    Lam=lam_mangoldt(N+1); ns=np.nonzero(Lam)[0]; ls=np.log(ns); cw=2*Lam[ns]/np.sqrt(ns)
    pole=A*B*2*np.sum(np.array(D)**-0.5)*np.sum(np.array(D)**0.5)/norm
    own=m*archdiag/norm; lpi=-math.log(math.pi)
    cross=0.0; pex=0.0; pnear=0.0
    for i in range(m):
        for j in range(m):
            if i==j: continue
            x=abs(L[i]-L[j])
            uu=np.linspace(max(x-2*w,1e-9),x+2*w,2001)
            cross+=-np.trapezoid(K(uu-x)*np.exp(-uu/2)/(1-np.exp(-2*uu)),uu)
            j0,j1=np.searchsorted(ls,x-2*w),np.searchsorted(ls,x+2*w)
            for k in range(j0,j1):
                val=-0.5*cw[k]*K(ls[k]-x)
                r=max(D[i]/D[j],D[j]/D[i])
                if abs(r-ns[k])<1e-9: pex+=val
                else: pnear+=val
    cross/=norm; pex/=norm; pnear/=norm
    print(f'{N:<8} {pole:5.3f}  {own:6.3f}  {cross:7.3f}  {lpi:6.3f}  {pex:9.3f}     {pnear:8.3f}    | {pole+own+cross+lpi+pex+pnear:6.3f}')
