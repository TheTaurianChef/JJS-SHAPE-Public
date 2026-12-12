import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np, scipy.linalg as la
sys.path.insert(0,_os.path.join(_HERE,'..')); import zside as Zs, design as D
n=6; rng=np.random.default_rng(23); x1=D.designed_positions(n,1.0,rng)
def NT(t): u=t/(2*np.pi); return u*np.log(u)-u+7/8
for T in (1000.0,1500.0,1900.0):
    w=np.log(T/(2*np.pi))/(n-1); dens=np.log(T/(2*np.pi))/(2*np.pi); x=x1*w; L=x-x.mean(); S=Zs.whiten(Zs.gram([(x,T)],w))
    a,b=T-np.pi/w-8/dens,T+np.pi/w+8/dens; t=np.linspace(a,b,40001); dt=t[1]-t[0]
    F=(np.exp(1j*np.outer(t,L))*Zs.bhat(1j*t,w,T)[:,None])@S          # F_c(t) = F @ c for unit c
    dF=np.gradient(F,dt,axis=0)
    A=2*np.real(F.conj().T@F)*dt*dens        # smooth form (density dN-bar ~ dens dt)
    smooth=la.eigvalsh(A)[0]
    # lemma: |Q(c) - Qbar(c)| <= 2 * osc(N - Nbar) * int |d|F_c|^2/dt| dt  <=  2*osc*2*sqrt(int|F|^2 int|F'|^2)
    E=np.real(F.conj().T@F)*dt; E1=np.real(dF.conj().T@dF)*dt
    # max over unit c of 2*sqrt(c'Ec * c'E1c) <= c'Ec + c'E1c scaled: use max of sqrt(lam_max(E)*lam_max(E1)) as a safe bound
    TV=2*np.sqrt(la.eigvalsh(E)[-1]*la.eigvalsh(E1)[-1])
    need=smooth/(2*TV)
    # observed swing of N - Nbar across the facet's stretch, real zeros
    z=Zs.Z[(Zs.Z>a)&(Zs.Z<b)]; tt=np.sort(np.concatenate([z-1e-9,z+1e-9,[a,b]]))
    Ncount=np.searchsorted(Zs.Z,tt)+0.0; dev=Ncount-NT(tt); osc=dev.max()-dev.min()
    real=Zs.room([(x,T)],w)
    print(f"T={T:.0f}: smooth room {smooth:.2f}, lemma constant 2·TV = {2*TV:.1f} → the lemma guarantees room > 0 only if the swing of N − N̄ across the stretch is below {need:.3f}; real swing here {osc:.2f}; actual room {real:.2f}")
# typical swing over many facets
osc=[]
for T in rng.uniform(1000,1900,300):
    w=np.log(T/(2*np.pi))/(n-1); dens=np.log(T/(2*np.pi))/(2*np.pi); a,b=T-np.pi/w-8/dens,T+np.pi/w+8/dens
    z=Zs.Z[(Zs.Z>a)&(Zs.Z<b)]; tt=np.sort(np.concatenate([z-1e-9,z+1e-9,[a,b]])); dev=np.searchsorted(Zs.Z,tt)-NT(tt); osc.append(dev.max()-dev.min())
print("swing of N − N̄ across a facet's stretch, 300 real facets: min %.2f, median %.2f, max %.2f"%(min(osc),np.median(osc),max(osc)))
