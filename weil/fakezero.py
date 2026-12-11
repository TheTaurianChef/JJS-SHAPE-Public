import numpy as np, math, scipy.linalg as la, sys
from fixedw import build, smallest
# move one true zero gamma0 off the line to 1/2 +- delta + i gamma0 and see if the family notices
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def test(N,w,j,delta):
    D,L,Q,G,U,ph=build(N,w); g0=Z[j]
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2
    Dl=np.subtract.outer(L,L)
    true=2*Phi(g0).real*np.cos(g0*Dl)
    tp=g0+1j*delta
    fake=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))
    return smallest(Q,G)[0], smallest(Q-true+fake,G)[0]
for N in [30030,510510]:
  for name,w in [('0.5/(logN)^2',0.5/math.log(N)**2),('0.5/logN',0.5/math.log(N)),('1/sqrtN',1/math.sqrt(N))]:
    for j,delta in [(0,0.1),(0,0.3),(99,0.1),(99,0.3)]:
        a,b=test(N,w,j,delta)
        print(f'N={N} {name:>13} w={w:.4f} zero #{j+1} (t={Z[j]:.1f}) moved {delta}: smallest {a:.3e} -> {b:.3e}',flush=True)
