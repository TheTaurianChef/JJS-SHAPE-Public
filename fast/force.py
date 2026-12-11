import numpy as np, math, scipy.linalg as la
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
P=[2,3,5,7,11,13,17,19,23]; N=math.prod(P); D=[1]
for p in P: D=D+[d*p for d in D]
D=np.array(sorted(D)); m=len(D); idx={d:i for i,d in enumerate(D)}
L=np.log(D); X=np.diag(L-0.5*math.log(N)); A=np.zeros((m,m)); V=np.zeros((m,m))
for i,d in enumerate(D):
    for p in P:
        if d%p: j=idx[d*p]; A[i,j]+=1/(2*math.log(p)); A[j,i]-=1/(2*math.log(p)); V[i,j]=V[j,i]=-math.log(p)/math.sqrt(p)
H0=0.5*(X@(1j*A)+(1j*A)@X)+V
E0,U0=la.eigh(H0); pos0=np.where(E0>1e-9)[0]; c=Z[0]/E0[pos0[0]]          # one overall scale: first level -> 14.13
K=10
def force(targets,iters=60):
    W=np.zeros(m)
    for it in range(iters):
        E,U=la.eigh(c*(H0+np.diag(W))); ip=np.where(E>1e-9)[0][:K]
        r=E[ip]-targets
        J=c*np.abs(U[:,ip].T)**2                       # dE_n/dW_j
        dW=np.linalg.lstsq(J,-r,rcond=None)[0]         # smallest change that moves the levels onto the targets
        W+=dW
        if np.abs(r).max()<1e-8: break
    E,U=la.eigh(c*(H0+np.diag(W))); ip=np.where(E>1e-9)[0]
    return W,E[ip]
def describe(W,name,pred,truth):
    omega=np.array([sum(d%p==0 for p in P) for d in D]); mu=(-1.0)**omega
    rL=np.corrcoef(W,L)[0,1]; rO=np.corrcoef(W,omega)[0,1]; rM=np.corrcoef(W,mu)[0,1]
    mirror=np.corrcoef(W,W[[idx[N//d] for d in D]])[0,1]
    err=np.abs(pred[K:K+5]-truth[K:K+5])
    print(f'{name:<30} size of correction {np.linalg.norm(W):.3f} | follows position r={rL:+.2f}, layer r={rO:+.2f}, Mobius r={rM:+.2f}, mirror-symmetric r={mirror:+.2f} | next 5 levels off their targets by {np.round(err,2)}')
W,Ez=force(Z[:K]); describe(W,'forced onto zeta zeros',Ez,Z)
rng=np.random.default_rng(3)
for t in range(3):
    # fake targets: a GUE-like sequence with the same average spacing as the zeros, from a random Hermitian matrix
    G=(rng.normal(size=(400,400))+1j*rng.normal(size=(400,400)))/math.sqrt(2); G=(G+G.conj().T)/2
    ev=np.sort(la.eigvalsh(G)); mid=ev[180:180+K+5]; fake=Z[0]+(mid-mid[0])*(Z[K-1]-Z[0])/(mid[K-1]-mid[0])
    W2,Ef=force(fake[:K]); describe(W2,f'forced onto fake zeros ({t+1})',Ef,fake)
print('unforced engine levels (scaled):',np.round(c*E0[pos0[:6]],2),'| zeta zeros:',np.round(Z[:6],2))
