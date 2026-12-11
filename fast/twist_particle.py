import numpy as np, math, scipy.linalg as la
def rstat(E):
    E=np.sort(E); s=np.diff(E); s=s[s>1e-9]; r=np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]); return r.mean()
k=10; P=[2,3,5,7,11,13,17,19,23,29][:k]; N=math.prod(P); D=[1]
for p in P: D=D+[d*p for d in D]
D=np.array(sorted(D)); idx={d:i for i,d in enumerate(D)}; m=len(D); L=np.log(D)
X=np.diag(L-0.5*math.log(N))
def build(phase):
    A=np.zeros((m,m),complex); V=np.zeros((m,m),complex)
    for i,d in enumerate(D):
        for a,p in enumerate(P):
            if d%p:
                j=idx[d*p]; ph=phase(d,a,p)
                A[i,j]+=ph/(2*math.log(p)); A[j,i]-=np.conj(ph)/(2*math.log(p))
                V[i,j]+=-math.log(p)/math.sqrt(p)*ph; V[j,i]=np.conj(V[i,j])
    H=0.5*(X@(1j*A)+(1j*A)@X)+1.0*V
    return (H+H.conj().T)/2
def bits(d): return [int(d%p==0) for p in P]
base=build(lambda d,a,p:1.0)
print('spacing ratio, no twist:', round(rstat(la.eigvalsh(base)),3))
for th in [1.0,5.0,14.13]:
    Ht=build(lambda d,a,p,th=th: np.exp(1j*th*math.log(p)))       # the arithmetic twist p^(i theta) on every prime edge
    same=np.allclose(np.sort(la.eigvalsh(Ht)),np.sort(la.eigvalsh(base)),atol=1e-9)
    print(f'twist p^(i*{th}): energy levels identical to no twist: {same}  (spacing {rstat(la.eigvalsh(Ht)):.3f})')
# a genuine magnetic flux: the phase on a p-edge depends on which earlier primes the corner already has
for phi in [0.3,1.0,2.0]:
    Hf=build(lambda d,a,p,phi=phi: np.exp(1j*phi*sum(bits(d)[:a])))
    print(f'genuine flux {phi}: spacing ratio {rstat(la.eigvalsh(Hf)):.3f}',flush=True)
print('reference: random 0.386, time-reversal kept ~0.53, broken (GUE) 0.603, zeta 0.617')
