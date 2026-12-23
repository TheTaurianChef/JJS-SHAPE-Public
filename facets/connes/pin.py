# Does the lowest state pin the zeros? (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, math, json, scipy.linalg as la
exec(open('ground.py').read().split("out = {}")[0])
TMAX=25.0
def realzeros(x,w,c):
    t=np.linspace(0.5,TMAX,60000); F=transform(x,w,c,t)
    ph=np.angle(F[np.argmax(abs(F))]); R=np.real(F*np.exp(-1j*ph))
    return int(np.sum(np.sign(R[:-1])!=np.sign(R[1:]))), t, R
P=97; m=48
L=0.5*math.log(P); w=2*L/(m+1); x=np.linspace(-L+w,L-w,m)
Q,G=pside.build(x,w,0.0); ev,V=la.eigh(Q,G)
full=L*(TMAX-0.5)/math.pi
print(f'primes <= {P}, {m} bumps, window half-length L = {L:.3f}; if every zero were real, about {full:.1f} would lie in 0.5 < t < {TMAX:.0f}')
print(' eigenvector k   eigenvalue     real zeros in range')
out=dict(eig=[],rand=[])
for k in range(12):
    n,_,_=realzeros(x,w,V[:,k]); out['eig'].append((k,float(ev[k]),n))
    print(f'   {k:2d}           {ev[k]:+.3e}      {n}')
rng=np.random.default_rng(4)
for par in (0,1):
    idx=[k for k in range(m) if (np.linalg.norm(V[:,k]-V[::-1,k])<1e-6)==(par==0)][:12]
    for r in range(3):
        c=V[:,idx]@rng.standard_normal(len(idx)); n,_,_=realzeros(x,w,c); out['rand'].append(n)
        print(f'   random mix of 12 {"even" if par==0 else "odd"} eigenvectors: {n} real zeros')
print('\nground state vs zeta, as more primes join:')
Zt=[z for z in zside.Z if z<TMAX]
for P2 in (13,29,53,97,151,211):
    x2,w2,c2,ev2,_,_=ground(P2,m)
    n,t,R=realzeros(x2,w2,c2)
    s=np.nonzero(np.sign(R[:-1])!=np.sign(R[1:]))[0]; zz=np.array([t[k]-R[k]*(t[k+1]-t[k])/(R[k+1]-R[k]) for k in s])
    err=[float(np.min(abs(zz-z))) for z in Zt]; hit=sum(e<0.01 for e in err)
    print(f'  primes <= {P2:3d}: {n} real zeros below {TMAX:.0f} (all-real count {0.5*math.log(P2)*(TMAX-0.5)/math.pi:.1f}); zeta zeros below {TMAX:.0f} hit within 0.01: {hit} of {len(Zt)}  (errors {np.round(err,4).tolist()})')
    out[f'P{P2}']=dict(n=n,err=err)
json.dump(out,open('pin.json','w'),indent=1,default=str)
