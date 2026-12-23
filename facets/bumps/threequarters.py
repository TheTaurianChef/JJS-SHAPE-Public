# Why do ~3/4 of a pure note's bumps hold a mirror zero? (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np
rng=np.random.default_rng(7)
def zeros(T,f):
    i=np.nonzero(np.sign(f[:-1])*np.sign(f[1:])<0)[0]; return T[i]-f[i]*(T[i+1]-T[i])/(f[i+1]-f[i])
def unfold(z,q): return z/(2*np.pi)*np.log(q*z/(2*np.pi*np.e))     # mean spacing 1
def share(a,b):
    # fraction of gaps (a_k, a_k+1) holding at least one point of b
    idx=np.searchsorted(b,a); return np.mean(np.diff(idx)>0)
for q,f in ((5,'line.npy'),(7,'line_q7.npy'),(13,'line_q13.npy')):
    L=np.load(f); T,A,B=L.T; za=unfold(zeros(T,A),q); zb=unfold(zeros(T,B),q)
    za=za[za>5]; zb=zb[zb>5]
    real=share(za,zb)
    sl=[share(za,np.sort(zb+rng.uniform(0,1))) for _ in range(200)]
    print(f'mod {q}: real {real:.3f}; mirror slid at random {np.mean(sl):.3f} +- {np.std(sl):.3f}')
# random-matrix pairs: CUE eigenphases, two independent matrices, unfolded to spacing 1
def cue(N):
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2); Q,R=np.linalg.qr(Z)
    Q=Q*(np.diag(R)/abs(np.diag(R))); th=np.sort(np.angle(np.linalg.eigvals(Q))%(2*np.pi)); return th*N/(2*np.pi)
s_cc=[];s_cp=[];s_cl=[];s_pp=[]
for _ in range(300):
    N=200; a=cue(N); b=cue(N); s_cc.append(share(a,b))
    p=np.sort(rng.uniform(0,N,N)); s_cp.append(share(a,p))
    lat=np.arange(N)+rng.uniform(0,1); s_cl.append(share(a,lat))
    p2=np.sort(rng.uniform(0,N,N)); s_pp.append(share(p2,p))
print(f'random-matrix gaps vs independent random-matrix points: {np.mean(s_cc):.3f}')
print(f'random-matrix gaps vs Poisson points (no repulsion):   {np.mean(s_cp):.3f}')
print(f'random-matrix gaps vs evenly spaced points (rigid):    {np.mean(s_cl):.3f}')
print(f'Poisson gaps vs Poisson points:                       {np.mean(s_pp):.3f}  (theory 1/2)')
