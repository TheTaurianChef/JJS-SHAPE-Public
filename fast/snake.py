import numpy as np, math, scipy.linalg as la
import fastbuild as fb
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
N=510510; P=[2,3,5,7,11,13,17]; w=0.5/math.log(N)
# the snake: climb by (c - p) each layer; when a prime outweighs the step, turn and halve... the step, then climb again
c=12.0; h=0.0; heights={}; ang=0.0
for p in P:
    rise=c-p
    if rise<0: ang+=math.pi/2; c=c/2+p; rise=c-p     # turn: halve, restart so the next primes are taken in
    h+=rise; heights[p]=h
D0=[1]
for p in P: D0=D0+[d*p for d in D0]
D,L,Q,G,U,ph=fb.build(D0,w,fb.cos2)
wt=np.array([1+sum(heights[p] for p in P if int(round(d))%p==0) for d in D])   # each divisor weighted by its height on the snake
print('layer heights:',{p:round(v,2) for p,v in heights.items()})
W=np.diag(wt)
Phi=lambda s: np.trapezoid(ph*np.exp(1j*s*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
print(f'plain shape : margin {fb.smallest(Q,G):+.6e} | bad zero {fb.smallest(Q+F,G):+.6e}')
print(f'snake-weighted: margin {fb.smallest(W@Q@W,W@G@W):+.6e} | bad zero {fb.smallest(W@(Q+F)@W,W@G@W):+.6e}')
