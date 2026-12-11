import numpy as np, math, scipy.linalg as la
from twist import build_chi
from fixedw import build, smallest
N=510510; nuc=[d for d in range(1,N+1) if N%d==0]; Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy')); w=0.05
chi4=lambda n:0 if n%2==0 else (1 if n%4==1 else -1)
chi3=lambda n:0 if n%3==0 else (1 if n%3==1 else -1)
D,L,Qz,G,U,ph=build(N,w)
_,_,Q4,_=build_chi(nuc,w,chi4,4,True); _,_,Q3,_=build_chi(nuc,w,chi3,3,True)
Q4=Q4.real; Q3=Q3.real
Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]
def bad(d):
    tp=g0+1j*d; return 2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
for name,Q,k in [('zeta (plain shape)',Qz,1),('square grid: zeta + mod-4 copy (Gaussian integers)',Qz+Q4,2),
                 ('triangle grid: zeta + mod-3 copy (Eisenstein integers)',Qz+Q3,2),('square + triangle together',Qz+Q4+Q3,3)]:
    print(f'{name:<58} per copy {smallest(Q,G)[0]/k:+.3e} | bad zero 0.1: {smallest(Q+bad(0.1),G)[0]/k:+.3e} | 0.3: {smallest(Q+bad(0.3),G)[0]/k:+.3e}',flush=True)
print('mod-4 copy alone',smallest(Q4,G)[0],' mod-3 copy alone',smallest(Q3,G)[0])
