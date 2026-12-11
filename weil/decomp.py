import numpy as np, math
from weil import lam_mangoldt
EG=0.5772156649015329
w=0.0006
sg=np.linspace(0,2*w,4001)
def Kx(s):
    v=np.linspace(-w,w-s,4001); return np.trapezoid(np.cos(np.pi*v/(2*w))**2*np.cos(np.pi*(v+s)/(2*w))**2,v)
Ktab=np.array([Kx(s) for s in sg]); K0=Ktab[0]
def K(s):
    s=np.abs(np.asarray(s,float)); o=np.interp(s,sg,Ktab); o[s>=2*w]=0; return o
U=np.linspace(-w,w,4001); ph=np.cos(np.pi*U/(2*w))**2
A=np.trapezoid(ph*np.exp(-U/2),U); B=np.trapezoid(ph*np.exp(U/2),U)
u=np.linspace(1e-7,2*w,200001)
archdiag=-EG*K0+2*(np.trapezoid((K0*np.exp(-2*u)-K(u)*np.exp(-u/2))/(1-np.exp(-2*u)),u)-0.5*K0*math.log(1-math.exp(-4*w)))
prev=None
print('N        pole   inf-own  inf-cross  log-pi   primes   | total   (all per unit size)')
for N in [6,30,210,2310,30030,510510]:
    D=np.array([d for d in range(1,N+1) if N%d==0]); m=len(D); L=np.log(D)
    norm=m*K0
    pole=A*B*2*np.sum(D**-0.5)*np.sum(D**0.5)/norm
    own=m*archdiag/norm
    # cross: sum over ordered pairs d != d' of -K-mass * e^{-x/2}/(1-e^{-2x}), x=|log d - log d'|
    x=np.abs(L[:,None]-L[None,:]); off=x>0
    Kmass=np.trapezoid(Ktab,sg)*2
    cross=-np.sum(Kmass*np.exp(-x[off]/2)/(1-np.exp(-2*x[off])))/norm
    lpi=-math.log(math.pi)*m*K0/norm
    Lam=lam_mangoldt(N+1)
    pr=0.0
    for i in range(m):
        for j in range(m):
            r=D[i]/D[j]
            rr=max(r,1/r)
            if rr>1 and abs(rr-round(rr))<1e-9 and Lam[int(round(rr))]>0:
                n=int(round(rr)); pr+=-Lam[n]/math.sqrt(n)*K0
    # diagonal prime contribution: n with log n < 2w: none
    pr/=norm
    tot=pole+own+cross+lpi+pr
    print(f'{N:<8} {pole:6.3f}  {own:7.3f}  {cross:8.3f}  {lpi:6.3f}  {pr:7.3f}   | {tot:6.3f}')
