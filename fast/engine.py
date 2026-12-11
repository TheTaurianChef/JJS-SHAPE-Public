import numpy as np, math, scipy.linalg as la
def rstat(E):
    E=np.sort(E); E=E[len(E)//5:4*len(E)//5]; s=np.diff(E); s=s[s>1e-9]; r=np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]); return r.mean()
k=9; P=[2,3,5,7,11,13,17,19,23][:k]; N=math.prod(P); D=[1]
for p in P: D=D+[d*p for d in D]
D=sorted(D); m=len(D)
nodes=[('main',d,d) for d in D]+[('copy',d,d+1) for d in D]     # copy: same corners, shifted to d+1 (addition)
pos=np.array([math.log(v) for _,_,v in nodes]); idx={(t,d):i for i,(t,d,_) in enumerate(nodes)}; n=len(nodes)
X=np.diag(pos-0.5*math.log(N))
def build(theta,couple=0.5,phases=None):
    A=np.zeros((n,n),complex); V=np.zeros((n,n),complex); e=0
    def link(i,j,w_mom,w_pull,ph):
        A[i,j]+=ph*w_mom; A[j,i]-=np.conj(ph)*w_mom; V[i,j]+=w_pull*ph; V[j,i]+=np.conj(w_pull*ph)
    for t in ('main','copy'):
        for d in D:
            for p in P:
                if d%p:
                    i,j=idx[(t,d)],idx[(t,d*p)]; ph=np.exp(1j*theta*(pos[j]-pos[i]))   # twist by actual position (log of the number)
                    if phases is not None: ph=phases[e%len(phases)]; e+=1
                    link(i,j,1/(2*(pos[j]-pos[i])),-math.log(p)/math.sqrt(p),ph)
    for d in D:   # addition rungs: main d <-> copy d+1
        i,j=idx[('main',d)],idx[('copy',d)]; ph=np.exp(1j*theta*(pos[j]-pos[i]))
        link(i,j,couple/(2*max(pos[j]-pos[i],1e-3)),couple,ph)
    H=0.5*(X@(1j*A)+(1j*A)@X)+V
    return (H+H.conj().T)/2
H0=build(0.0)
print(f'{n} states: no twist, spacing {rstat(la.eigvalsh(H0)):.3f}')
for th in [1.0,5.0,14.13,40.0]:
    print(f'twist theta={th}: spacing {rstat(la.eigvalsh(build(th))):.3f}',flush=True)
rng=np.random.default_rng(1)
print(f'control, random phases on every edge: spacing {rstat(la.eigvalsh(build(0.0,phases=np.exp(2j*np.pi*rng.random(100000))))):.3f}')
print('reference: random levels 0.386, time-reversal kept 0.536, broken (GUE) 0.603, zeta 0.617')
