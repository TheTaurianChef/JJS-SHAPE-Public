import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np, scipy.linalg as la
sys.path.insert(0,_HERE); sys.path.insert(0,_os.path.join(_HERE,'..'))
import gue as G, zside as Zs, design as D
n=6; rng=np.random.default_rng(23); x1=D.designed_positions(n,1.0,rng); out=[]
for i in range(3000):
    T=rng.uniform(1000,1900); w=np.log(T/(2*np.pi))/(n-1); dens=np.log(T/(2*np.pi))/(2*np.pi); R=np.pi/w+8/dens
    m=int(round(2*R*dens))+6; u=G.gue_block(m,rng); u=u-u.mean()+rng.uniform(-.5,.5); local=T+u/dens; local=local[np.abs(local-T)<R]
    x=x1*w; r=G.room_with(T,x,w,local,R)
    near=local[np.abs(local-T)<np.pi/w+3/dens]; L=x-x.mean()
    # how the facet's bumps "see" the nearby zeros: matrix rows = zeros, cols = bumps
    M=np.exp(1j*np.outer(near,L))*Zs.bhat(1j*near,w,T)[:,None]
    S=Zs.whiten(Zs.gram([(x,T)],w)); MS=M@S; sv=la.svdvals(np.vstack([MS.real,MS.imag]))*np.sqrt(2)
    out.append((r,sv.min()**2,sv.max()))
A=np.array(out); y=np.log(A[:,0])
print("corr(log room, log smallest singular value squared of the real zeros-by-bumps matrix):",round(np.corrcoef(y,np.log(A[:,1]))[0,1],2))
b=np.polyfit(np.log(A[:,1]),y,1); print("fit: log room ≈ %.2f·log(sv_min) + %.2f; explains %.0f%%"%(b[0],b[1],100*np.corrcoef(y,np.log(A[:,1]))[0,1]**2))
o=np.argsort(A[:,0])[:8]; print("weakest rooms",np.round(A[o,0],3).tolist()); print("their sv_min",np.round(A[o,1],4).tolist(),"| median sv_min",round(np.median(A[:,1]),4))
