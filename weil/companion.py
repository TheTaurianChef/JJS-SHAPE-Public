import numpy as np, math, scipy.linalg as la
from fixedw import build
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def run(n,span,w):
    h=span/(n-1); D=np.exp(h*np.arange(n))
    D,L,Q,G,U,ph=build(int(math.exp(span)),w,D)
    gv,gV=la.eigh(G); k=gv>1e-9*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.T@Q@S); c=S@V[:,0]
    pal=np.dot(c,c[::-1])/np.dot(c,c)
    # g-hat(t) ~ sum c_j e^{i t j h} = P(z) with z = e^{i t h}: zeros of zeta <-> roots of P on the unit circle
    C=np.diag(np.ones(n-2),-1); C[0,:]=-c[-2::-1]/c[-1]          # companion matrix of P
    r=la.eigvals(C)
    t=np.angle(r)/h; rad=np.abs(r)
    on=np.abs(np.log(rad))<1e-6
    tmax=math.pi/h
    zt=Z[Z<min(tmax,150)]
    tt=np.sort(t[on&(t>0)])
    hit=[np.min(np.abs(tt-g)) for g in zt]
    print(f'{n} rungs, step {h:.4f} (sees t up to {tmax:.0f}), w={w}: lowest {ev[0]:.2e}, palindromic {pal:+.3f}')
    print(f'   companion matrix: {n-1} eigenvalues, {on.sum()} on the unit circle, {(~on).sum()} off it (smallest |log r| off circle: {np.min(np.abs(np.log(rad[~on]))) if (~on).any() else float("nan"):.2e})')
    print(f'   zeta zeros below {zt[-1]:.0f}: {len(zt)}; matched within 0.01 by a circle eigenvalue: {sum(d<=0.01 for d in hit)}; first 10 errors',' '.join(f'{d:.4f}' for d in hit[:10]))
    return t,rad,on
for n,span,w in [(128,math.log(510510),0.05),(256,math.log(9699690),0.04)]:
    run(n,span,w)
