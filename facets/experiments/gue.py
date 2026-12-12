import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np, json, time
sys.path.insert(0,_os.path.join(_HERE,'..')); import zside as Zs, design as D
import scipy.linalg as la
Zreal=Zs.Z.copy(); n=6
def gue_block(m,rng,N=240):
    A=rng.normal(size=(N,N))+1j*rng.normal(size=(N,N)); H=(A+A.conj().T)/2
    e=np.linalg.eigvalsh(H)/np.sqrt(N)   # semicircle on [-2,2]
    mid=N//2; s=e[mid-m//2-2:mid+m//2+3]
    # unfold near centre: density rho(0)=N/pi per unit of e*sqrt(N)... use local mean spacing
    sp=np.mean(np.diff(e[mid-20:mid+20])); return (s-s.mean())/sp
def poisson_block(m,rng): return np.cumsum(rng.exponential(1.0,m+5))
def room_with(T,x,w,local,R):
    keep=Zreal[np.abs(Zreal-T)>=R]; Zs.Z=np.sort(np.concatenate([keep,local]))
    r=Zs.room([(x,T)],w); Zs.Z=Zreal; return r
def sample(kind,T,rng,pool):
    w=np.log(T/(2*np.pi))/(n-1); dens=np.log(T/(2*np.pi))/(2*np.pi); R=np.pi/w+8/dens
    x=pool[rng.integers(len(pool))]*w
    if kind=='real': local=Zreal[np.abs(Zreal-T)<R]
    else:
        m=int(round(2*R*dens))+6
        u=gue_block(m,rng) if kind=='gue' else poisson_block(m,rng)
        u=u-u.mean()+rng.uniform(-.5,.5); local=T+u/dens; local=local[np.abs(local-T)<R]
    return room_with(T,x,w,local,R)
if __name__=='__main__':
    rng=np.random.default_rng(0)
    pool=[D.designed_positions(n,1.0,rng) for _ in range(60)]   # unit-w designs, scaled by w
    out={}
    for kind,N in (('real',400),('gue',4000),('poisson',2000)):
        t=time.time(); R=np.array([sample(kind,rng.uniform(1000,1900),rng,pool) for _ in range(N)])
        q=lambda p: np.percentile(R,p)
        print(f"{kind:7s} ({N} facets, {time.time()-t:.0f}s): min {R.min():.3f} | 0.1% {q(0.1):.3f} | 1% {q(1):.3f} | 5% {q(5):.3f} | median {q(50):.3f} | share<0.2 {np.mean(R<0.2):.4f} share<0.1 {np.mean(R<0.1):.4f} share<0.05 {np.mean(R<0.05):.4f}",flush=True)
        out[kind]=R.tolist()
    json.dump(out,open(_os.path.join(_HERE,'gue.json'),'w'))
    