import numpy as np, math
from fixedw import build, smallest
zon=np.load('dhzeros.npy')
off=[(0.8085171825,85.69934849),(0.6508300806,114.1633427),(0.5743560505,166.4793059),(0.7242576946,176.7024612)]
def run(N,w):
    D_,L,Q,G,U,ph=build(N,w)
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*np.asarray(t)[...,None]*U),U,axis=-1)**2
    Dl=np.subtract.outer(L,L)
    P=Phi(zon).real; Qon=np.einsum('k,ijk->ij',2*P,np.cos(Dl[:,:,None]*zon))
    tt=np.arange(300,40/w,0.25); dens=np.log(5*tt/(2*np.pi))/(2*np.pi)
    Pt=Phi(tt).real; Qon+=np.einsum('k,ijk->ij',2*Pt*dens*0.25,np.cos(Dl[:,:,None]*tt))   # smoothed tail above 300
    Qoff=np.zeros_like(Qon)
    for b,g in off:
        for t in (g+1j*(b-.5), g-1j*(b-.5)): Qoff+=2*np.real(Phi(t)*np.cos(t*Dl))
    a=smallest(Qon,G)[0]; b=smallest(Qon+Qoff,G)[0]
    print(f'N={N:>6} w={w:.4f}: DH line-only {a:+.3e} | DH with its 4 off-line pairs {b:+.3e}',flush=True)
for N in [30030,510510]:
    for w in [0.04,0.02,0.01,0.005]: run(N,w)
