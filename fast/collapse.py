import numpy as np, math, scipy.linalg as la
def primes_upto(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return np.nonzero(s)[0]
PRall=primes_upto(30_000_000)
def ladder(L,h=0.25,g=1.0,shuffle=None):
    M=int(round(L/h))+1; x=np.arange(M)*h-L/2
    A=np.zeros((M,M))
    for j in range(M-1): A[j,j+1]=1/(2*h); A[j+1,j]=-1/(2*h)
    H=0.5*(np.diag(x)@(1j*A)+(1j*A)@np.diag(x))
    ps=PRall[PRall<=math.exp(L)]; s=np.rint(np.log(ps)/h).astype(int)
    w=np.bincount(s,weights=np.log(ps)/ps,minlength=M+1)[:M]     # every prime up to e^L, binned by log p; Mertens weight ~h per bin + wobble
    if shuffle is not None: w=w[1:]; w=np.concatenate([[0],shuffle.permutation(w)])
    V=np.zeros((M,M))
    for sh in range(1,M):
        if w[sh]: V+=np.diag(np.full(M-sh,-g*w[sh]),sh)+np.diag(np.full(M-sh,-g*w[sh]),-sh)
    E=la.eigvalsh(H+V); return np.sort(E[E>1e-9])
def layers(k):
    P=list(primes_upto(200)[:k]); N=math.prod(P)
    from itertools import combinations
    xs=[np.mean([sum(math.log(p) for p in c) for c in combinations(P,j)]) for j in range(k+1)]
    x=np.array(xs)-math.log(N)/2; M=k+1; A=np.zeros((M,M)); V=np.zeros((M,M))
    for j in range(k):
        hop=1/(2*(x[j+1]-x[j])); A[j,j+1]=hop; A[j+1,j]=-hop
        V[j,j+1]=V[j+1,j]=-np.mean([math.log(p)/math.sqrt(p) for p in P])
    E=la.eigvalsh(0.5*(np.diag(x)@(1j*A)+(1j*A)@np.diag(x))+V); return np.sort(E[E>1e-9]),math.log(N)
def bulk(E):
    n=len(E); a,b=E[n//8],E[n//2]; return (n//2-n//8)/(b-a) if b>a else float('nan')
print('LAYER engine (one state per layer of the cube):')
for k in [5,7,9,11,15,20,30]:
    E,L=layers(k); print(f'  {k} primes  log N {L:6.1f}  states {k+1:3d}  positive levels {len(E):3d}  bulk density {bulk(E):.3f}  density/logN {bulk(E)/L:.4f}')
print('LADDER engine (evenly spaced in log, step 0.25, every prime up to e^L):')
for L in [6,8,10,12,14,16,17]:
    E=ladder(L); r=bulk(E)
    print(f'  span L {L:3d}  states {int(L/0.25)+1:3d}  primes {int((PRall<=math.exp(L)).sum()):8d}  positive levels {len(E):3d}  bulk density {r:.3f}  density/L {r/L:.4f}')
# spacing ratio of ladder at largest size, real vs shuffled prime weights
def rr(E):
    s=np.diff(E[len(E)//8:len(E)//2]); s=s[s>1e-12]; return np.mean(np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]))
E=ladder(17); print(f'  spacing ratio at L=17: real primes {rr(E):.3f}', end='')
rng=np.random.default_rng(1)
print(' | shuffled:', [round(rr(ladder(17,shuffle=rng)),3) for _ in range(3)], '| zeta zeros 0.60, Poisson 0.39')
