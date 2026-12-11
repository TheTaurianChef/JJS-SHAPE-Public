import numpy as np, math
from fixedw import build, smallest
zon=np.load('dhzeros.npy'); zz=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy')); zz=zz[zz<300]
off=[(0.8085171825,85.69934849),(0.6508300806,114.1633427),(0.5743560505,166.4793059),(0.7242576946,176.7024612)]
def run(N,w,D=None,label='shape'):
    D_,L,Q,G,U,ph=build(N,w,D)
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2
    Dl=np.subtract.outer(L,L)
    on=lambda zs: sum(2*Phi(g).real*np.cos(g*Dl) for g in zs)
    Qon=on(zon); Qoff=np.zeros_like(Qon)
    for b,g in off:
        d=b-0.5
        for t in (g+1j*d, g-1j*d): Qoff+=2*np.real(Phi(t)*np.cos(t*Dl))
    print(f'N={N:>6} w={w:.4f} {label:>14} ({len(D_)} bumps): zeta {smallest(on(zz),G)[0]:+.3e} | DH line-only {smallest(Qon,G)[0]:+.3e} | DH full {smallest(Qon+Qoff,G)[0]:+.3e}',flush=True)
def P(N): return [p for p in range(2,N+1) if N%p==0 and all(p%q for q in range(2,int(p**.5)+1))]
for N in [210,2310,30030]:
    base=[d for d in range(1,N+1) if N%d==0]
    for w in [0.5/math.log(N),0.1,0.2]:
        run(N,w,base,'shape'); run(N,w,base+[p*p for p in P(N)],'shape+squares')
