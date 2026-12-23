# Why a zero leaves the line: watch a mirrored pair form (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np
from sympy import primerange
P=list(primerange(2,32)); top=P[-1]
lam_lst=np.linspace(0,1,201)
t=np.linspace(13,19,60001)
def Z(t,lam):  # G on the line s = 1/2 + it is REAL: sum c_p * 2cos(t log(p^3-1))
    tot=0
    for p in P:
        w=1.0 if p==top else lam
        tot=tot+w*(p**3+1)*2*np.cos(t*np.log(p**3-1))
    return tot
print(' lam   sign changes in [13,19]   smallest |bump| between neighbouring zeros (scaled)')
prev=None
for lam in lam_lst:
    z=Z(t,lam); s=np.sign(z); idx=np.where(s[1:]!=s[:-1])[0]; n=len(idx)
    bumps=[np.max(np.abs(z[idx[i]:idx[i+1]+1])) for i in range(n-1)]
    mb=min(bumps)/np.max(np.abs(z)) if bumps else np.nan
    if prev is None or n!=prev or abs(lam*20-round(lam*20))<1e-9:
        print(f'{lam:5.3f}   {n:3d}                       {mb:.4f}')
    prev=n
# zoom on the collision
lo,hi=0,1
n0=None
for lam in lam_lst:
    z=Z(t,lam); n=int(np.sum(np.sign(z[1:])!=np.sign(z[:-1])))
    if n0 is None: n0=n
    if n<n0: hi=lam; break
    lo=lam
for _ in range(40):
    m=(lo+hi)/2; z=Z(t,m); n=int(np.sum(np.sign(z[1:])!=np.sign(z[:-1])))
    lo,hi=(m,hi) if n==n0 else (lo,m)
z=Z(t,lo); s=np.sign(z); idx=np.where(s[1:]!=s[:-1])[0]
gaps=np.diff(t[idx]); j=np.argmin(gaps)
print(f'\ncollision at lam = {lo:.6f}: the two zeros at t = {t[idx[j]]:.4f} and {t[idx[j+1]]:.4f} merge (gap {gaps[j]:.4f});')
seg=z[idx[j]:idx[j+1]+1]; print(f'the bump between them: height {np.max(np.abs(seg)):.3e} (vs typical swing {np.max(np.abs(z)):.3e}) -> touches zero, then the pair leaves the line')
# what is pushing: contributions of each prime at the collision point
tc=(t[idx[j]]+t[idx[j+1]])/2
print(f'\nat t = {tc:.3f}, each prime\'s push (weight x cos): ')
for p in P:
    w=1.0 if p==top else lo
    print(f'  p={p:2d}: {w*(p**3+1)*2*np.cos(tc*np.log(p**3-1)):+12.1f}')
