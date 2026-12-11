import numpy as np, math, scipy.linalg as la, cmath
from twist import build_chi
from fixedw import build, smallest
N=510510; nuc=[d for d in range(1,N+1) if N%d==0]
q=19; dlog={pow(2,j,q):j for j in range(q-1)}
def chik(k): return lambda n: 0 if n%q==0 else cmath.exp(2j*math.pi*k*dlog[n%q]/(q-1))
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
for w in [0.05]:
    D,L,Qz,G,_,_=build(N,w)
    mins=[smallest(Qz,G)[0]]; Qsum=Qz.astype(complex).copy()
    for k in range(1,q-1):
        _,_,Qc,_=build_chi(nuc,w,chik(k),q,odd=(k%2==1))
        lam=smallest(Qc,G)[0] if False else la.eigvalsh(*(lambda S:(S.conj().T@Qc@S,))( (lambda gv,gV:gV[:,gv>1e-9*gv.max()]/np.sqrt(gv[gv>1e-9*gv.max()]))(*la.eigh(G)) ))[0]
        mins.append(lam); Qsum+=Qc
        print(f'  copy twisted by character {k:>2} mod {q} ({"odd" if k%2 else "even"}): smallest {lam:+.3e}',flush=True)
    S=(lambda gv,gV:gV[:,gv>1e-9*gv.max()]/np.sqrt(gv[gv>1e-9*gv.max()]))(*la.eigh(G))
    tot=la.eigvalsh(S.T@Qsum@S)[0]/(q-1)
    print(f'w={w}: zeta copy {mins[0]:+.3e}; twisted copies min {min(mins[1:]):+.3e}, max {max(mins[1:]):+.3e}; all {q-1} copies together (per copy) {tot:+.3e}')
    print('  imag part of the summed matrix (should vanish):',np.abs(Qsum.imag).max())
    _,L,_,_,U,ph=build(N,w)
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L)
    for j,dlt in [(0,0.1),(0,0.3),(0,0.45)]:
        g0=Z[j]; tp=g0+1j*dlt
        F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
        print(f'  bad zero planted in the zeta copy (moved {dlt}): zeta copy alone {smallest(Qz+F,G)[0]:+.3e} | all copies together (per copy) {la.eigvalsh(S.T@(Qsum.real+F)@S)[0]/(q-1):+.3e}')
