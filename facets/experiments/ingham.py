import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np, scipy.linalg as la
sys.path.insert(0,_os.path.join(_HERE,'..')); import zside as Zs, design as D
n=6; rng=np.random.default_rng(23); x1=D.designed_positions(n,1.0,rng)
for T in (1000.0,1500.0,1900.0):
    w=np.log(T/(2*np.pi))/(n-1); dens=np.log(T/(2*np.pi))/(2*np.pi); x=x1*w; L=x-x.mean(); S=Zs.whiten(Zs.gram([(x,T)],w))
    # continuous version: replace the sum over zeros by dens * integral over heights (both signs as in the form)
    t=np.linspace(T-np.pi/w-8/dens,T+np.pi/w+8/dens,20001); dt=t[1]-t[0]
    M=np.exp(1j*np.outer(t,L))*Zs.bhat(1j*t,w,T)[:,None]; MS=M@S
    C=2*dens*dt*np.real(MS.conj().T@MS); cont=la.eigvalsh(C)[0]
    # actual room with the real zeros
    real=Zs.room([(x,T)],w)
    # Ingham's continuous bound for the bare exponentials over the window |t-T|<pi/w with gaps >= g
    g=np.diff(np.sort(x)).min(); Rw=np.pi/w; ing=(2*Rw/np.pi)*max(0,1-(np.pi/(g*Rw))**2)
    # discretisation: frequency span X of the bump sum, mean zero spacing; Bernstein-type error scale ~ X * spacing
    X=x.max()-x.min()+2*w
    print(f"T={T:.0f}: continuous room {cont:.3f} | actual room at the real zeros {real:.3f} | Ingham factor for the window {ing:.3f} (gap {g:.2f}, needs > {np.pi/Rw:.2f}) | span x spacing = {X*(1/dens):.1f} (classical sampling needs < ~1)")
