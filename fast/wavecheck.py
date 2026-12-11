import numpy as np, math
import fastbuild as fb
from wave import build_mixed, badzero, snake_heights, profiles, Z
def setup(N,seed=None):
    P=[p for p in [2,3,5,7,11,13,17,19,23] if N%p==0]; H=snake_heights(P); D0=[1]
    for p in P: D0=D0+[d*p for d in D0]
    hd=np.array([sum(H[p] for p in P if d%p==0) for d in D0]); wave=np.sin(2*np.pi*hd/(max(hd)/3))
    cls=np.clip(np.round((wave+1)/2*4),0,4).astype(int)
    if seed is not None: cls=np.random.default_rng(seed).permutation(cls)
    return D0,cls
N=510510; w=0.5/math.log(N)
D0,cls=setup(N); D,L,Q,G,cc,U=build_mixed(D0,w,cls,profiles)
# check against the zeros: Q = 2 sum_gamma phihat_a phihat_b cos(gamma * dx)
fh=lambda p,t: np.trapezoid(p(U/w)*np.exp(1j*t*U),U).real
Fz=np.array([[fh(profiles[c],g) for g in Z] for c in range(5)])
Fd=Fz[cc]; Qz=2*np.einsum('ik,jk,ijk->ij',Fd,Fd,np.cos(np.subtract.outer(L,L)[:,:,None]*Z))
print('snake wave at 510,510: margin from primes',f'{fb.smallest(Q,G):.4e}','| from 1500 zeros',f'{fb.smallest(Qz,G):.4e}')
print('class counts (0.1,0.3,0.5,0.7,0.9):',np.bincount(cls,minlength=5))
for s in range(4):
    D0,cr=setup(N,seed=s); D,L,Q,G,cc,U=build_mixed(D0,w,cr,profiles); F=badzero(L,cc,profiles,U,w)
    print(f'random shuffle {s} of the same shapes: margin {fb.smallest(Q,G):+.3e} | bad zero {fb.smallest(Q+F,G):+.3f}',flush=True)
N=223092870; w=0.5/math.log(N)
for name,seed in [('snake wave',None)]:
    D0,c=setup(N,seed); D,L,Q,G,cc,U=build_mixed(D0,w,c,profiles); F=badzero(L,cc,profiles,U,w)
    print(f'N={N:,} {name}: margin {fb.smallest(Q,G):+.3e} | bad zero {fb.smallest(Q+F,G):+.3f}',flush=True)
D0,_=setup(N); D,L,Q,G,cc,U=build_mixed(D0,w,np.full(len(D0),4),profiles); F=badzero(L,cc,profiles,U,w)
print(f'N={N:,} all plateau 0.9: margin {fb.smallest(Q,G):+.3e} | bad zero {fb.smallest(Q+F,G):+.3f}')
