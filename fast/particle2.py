import numpy as np, math, scipy.linalg as la
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def rstat(E):
    E=np.sort(E); s=np.diff(E); s=s[s>1e-9]; r=np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]); return r.mean()
rng=np.random.default_rng(0)
for k in [9,10]:
    P=[2,3,5,7,11,13,17,19,23,29][:k]; N=math.prod(P); D=[1]
    for p in P: D=D+[d*p for d in D]
    D=np.array(sorted(D)); idx={d:i for i,d in enumerate(D)}; m=len(D)
    X=np.diag(np.log(D)-0.5*math.log(N)); A=np.zeros((m,m)); V=np.zeros((m,m)); Vc=np.zeros((m,m)); orb={}
    for i,d in enumerate(D):
        for p in P:
            if d%p:
                j=idx[d*p]; A[i,j]+=1/(2*math.log(p)); A[j,i]-=1/(2*math.log(p))
                V[i,j]=V[j,i]=-math.log(p)/math.sqrt(p)               # the primes' pull from Weil's test
                key=min((d,d*p),(N//(d*p),N//d))                       # mirror pair of this edge
                if key not in orb: orb[key]=rng.choice([-1,1])*math.log(p)/math.sqrt(p)*rng.uniform(0.5,1.5)
                Vc[i,j]=Vc[j,i]=orb[key]                               # control: same edges, scrambled weights
    H0=0.5*(X@(1j*A)+(1j*A)@X)
    R=np.zeros((m,m))
    for i,d in enumerate(D): R[i,idx[N//d]]=1
    vals,vecs=la.eigh(R); sec=[vecs[:,np.isclose(vals,s)] for s in (1,-1)]
    def stats(H):
        rs=[]; allE=[]
        for Vs in sec:
            Es=la.eigvalsh(Vs.conj().T@H@Vs); allE+=list(Es); mid=np.sort(Es)[len(Es)//5:4*len(Es)//5]; rs.append(rstat(mid))
        return np.mean(rs), np.sort(allE)
    print(f'{k} primes ({m} states), commutes with mirror: {np.abs(V@R-R@V).max()<1e-12}')
    for lam in [0,0.25,0.5,1,2,4]:
        r1,E1=stats(H0+lam*V); r2,_=stats(H0+lam*Vc)
        print(f'   pull strength {lam:>4}: spacing ratio with the primes\' pull {r1:.3f} | with scrambled pull (control) {r2:.3f} | levels span {E1.min():.1f}..{E1.max():.1f}',flush=True)
print('reference: random 0.386, nucleus-like GUE 0.603, zeta zeros 0.617')
