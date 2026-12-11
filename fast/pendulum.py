import numpy as np, math, scipy.linalg as la
def rstat(E):
    E=np.sort(E); E=E[len(E)//5:4*len(E)//5]; s=np.diff(E); s=s[s>1e-9]; r=np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]); return r.mean()
k=9; P=[2,3,5,7,11,13,17,19,23][:k]; N=math.prod(P); D=[1]
for p in P: D=D+[d*p for d in D]
D=sorted(D); m=len(D)
def run(omegas,eps=0.3,theta=14.13,label=''):
    swing=lambda d: 1+eps*sum(math.cos(w*math.log(d)+j*2.1) for j,w in enumerate(omegas))/max(1,len(omegas))
    pos=np.array([math.log(d) for d in D]+[math.log(d*swing(d)) for d in D]); n=2*m; idx={d:i for i,d in enumerate(D)}
    X=np.diag(pos-pos.mean()); A=np.zeros((n,n),complex); V=np.zeros((n,n),complex)
    def link(i,j,wm,wp,ph):
        A[i,j]+=ph*wm; A[j,i]-=np.conj(ph)*wm; V[i,j]+=wp*ph; V[j,i]+=np.conj(wp*ph)
    for off in (0,m):
        for d in D:
            for p in P:
                if d%p: i,j=off+idx[d],off+idx[d*p]; link(i,j,1/(2*abs(pos[j]-pos[i])+1e-9),-math.log(p)/math.sqrt(p),np.exp(1j*theta*math.log(p)))
    for d in D:
        i,j=idx[d],m+idx[d]; link(i,j,0.5/max(abs(pos[j]-pos[i]),0.05),0.5,np.exp(1j*theta*(pos[j]-pos[i])))
    H=0.5*(X@(1j*A)+(1j*A)@X)+V; H=(H+H.conj().T)/2
    tw=[abs(theta*(math.log(swing(d*p))-math.log(swing(d)))) for d in D for p in P if d%p]
    lo=np.mean([t for t,(d) in zip(tw,[d for d in D for p in P if d%p]) if d<1000]); hi=np.mean([t for t,(d) in zip(tw,[d for d in D for p in P if d%p]) if d>10**6])
    r=rstat(la.eigvalsh(H)); r0=rstat(la.eigvalsh(np.real(H)+0*H))
    print(f'{label:<38} twist on small loops {lo:.2f}, on loops past a million {hi:.2f} | spacing {r:.3f}',flush=True)
run([],eps=0.0,label='no pendulum (copy on top: control)')
run([14.13],label='single pendulum tuned to 14.13')
run([14.13,21.02,25.01],label='trifold, tuned to the first 3 zeros')
run([10.0,17.0,23.0],label='trifold, untuned (10, 17, 23)')
run([3.0,7.0,11.0],label='trifold, slow swings (3, 7, 11)')
print('reference: random 0.386, time-reversal kept 0.536, broken (GUE) 0.603, zeta 0.617')
