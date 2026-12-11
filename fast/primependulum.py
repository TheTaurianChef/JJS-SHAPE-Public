import numpy as np, math, scipy.linalg as la
X=10**7
s=np.ones(X+1,bool); s[:2]=False
for i in range(2,int(X**.5)+1):
    if s[i]: s[i*i::i]=False
lam=np.where(s,np.log(np.arange(X+1,dtype=float).clip(1)),0.0)
for p in np.nonzero(s[:int(X**.5)+1])[0]:
    q=int(p)*int(p)
    while q<=X: lam[q]=math.log(p); q*=int(p)
psi=np.cumsum(lam)
def rstat(E):
    E=np.sort(E); E=E[len(E)//5:4*len(E)//5]; s_=np.diff(E); s_=s_[s_>1e-9]; r=np.minimum(s_[1:],s_[:-1])/np.maximum(s_[1:],s_[:-1]); return r.mean()
P=[2,3,5,7,11,13,17,19]; N=math.prod(P); D=[1]
for p in P: D=D+[d*p for d in D]
D=sorted(D); m=len(D); idx={d:i for i,d in enumerate(D)}
wob={d:(psi[d]-d)/math.sqrt(d) for d in D}
sd=np.std(list(wob.values()))
def engine(swing,theta=14.13,label=''):
    pos=np.array([math.log(d) for d in D]+[math.log(d*swing[d]) for d in D]); n=2*m
    Xm=np.diag(pos-pos.mean()); A=np.zeros((n,n),complex); V=np.zeros((n,n),complex)
    def link(i,j,wm,wp,ph):
        A[i,j]+=ph*wm; A[j,i]-=np.conj(ph)*wm; V[i,j]+=wp*ph; V[j,i]+=np.conj(wp*ph)
    for off in (0,m):
        for d in D:
            for p in P:
                if d%p: i,j=off+idx[d],off+idx[d*p]; link(i,j,1/(2*abs(pos[j]-pos[i])+1e-9),-math.log(p)/math.sqrt(p),np.exp(1j*theta*math.log(p)))
    for d in D:
        i,j=idx[d],m+idx[d]; link(i,j,0.5/max(abs(pos[j]-pos[i]),0.05),0.5,np.exp(1j*theta*(pos[j]-pos[i])))
    H=0.5*(Xm@(1j*A)+(1j*A)@Xm)+V; H=(H+H.conj().T)/2
    tw=[(d,abs(theta*(math.log(swing[d*p])-math.log(swing[d])))) for d in D for p in P if d%p]
    lo=np.mean([t for d,t in tw if d<1000]); hi=np.mean([t for d,t in tw if d>10**5])
    print(f'{label:<44} twist small loops {lo:.2f}, past 100,000 {hi:.2f} | spacing {rstat(la.eigvalsh(H)):.3f}',flush=True)
eps=0.3/sd
engine({d:math.exp(eps*wob[d]) for d in D},label="pendulum swung by the primes' own wobble")
rng=np.random.default_rng(0); vals=list(wob.values())
for r in range(3):
    sh=rng.permutation(vals); engine({d:math.exp(eps*v) for d,v in zip(D,sh)},label=f'same swings, shuffled among corners ({r+1})')
engine({d:math.exp(0.3*math.cos(14.13*math.log(d))) for d in D},label='single pendulum at 14.13 (for comparison)')
print('reference: random 0.386, time-reversal kept 0.536, broken (GUE) 0.603, zeta 0.617')
