"""Do the zeros need the primes to stay independent? (Jason Viera Sr.)
(a) independence meter for prime terms in the strip; (b) Weil (ACLG window) form with pq-coupling, leak-coupling, or
equal-size independent noise on the prime weights; lowest eigenvalue < -1e-9 = positivity broken."""
import numpy as np, math, json, sys
from scipy.linalg import eigh
sys.path.insert(0,'facets/aclg'); import qw2
EG=qw2.EG
def parts(l2,N):
    """Return A (non-prime part) and a function B(y) (unit prime weight at log-position y), both in the real even/odd bases."""
    L=math.log(l2); y,w=qw2.nodes(L); k=np.exp(y/2)/(np.exp(y)-np.exp(-y)); rho=2*np.cosh(y/2)-k
    ns=np.arange(-N,N+1); D=ns[None,:]-ns[:,None]
    Sn=np.array([np.sum(w*rho*np.sin(2*math.pi*n*y/L)) for n in ns])
    with np.errstate(divide='ignore',invalid='ignore'): A=(Sn[:,None]-Sn[None,:])/(math.pi*D)
    for i,n in enumerate(ns):
        c=np.cos(2*math.pi*n*y/L); t=2*(1-y/L)*c
        WR=math.log(4*math.pi)+EG+np.sum(w*(t-2*np.exp(-y/2))*k)-2*math.atanh(math.exp(-L))
        A[i,i]=np.sum(w*t*2*np.cosh(y/2))-WR
    U=np.zeros((2*N+1,2*N+1),complex); idx={n:i for i,n in enumerate(ns)}; U[idx[0],0]=1; ev=[0]; od=[]
    for j in range(1,N+1):
        U[idx[j],2*j-1]=U[idx[-j],2*j-1]=1/math.sqrt(2); ev.append(2*j-1)
        U[idx[j],2*j]=-1j/math.sqrt(2); U[idx[-j],2*j]=1j/math.sqrt(2); od.append(2*j)
    def real(Q):
        R=(U.conj().T@Q@U).real; R=(R+R.T)/2; return R[np.ix_(ev,ev)],R[np.ix_(od,od)]
    def B(yp):
        s=np.sin(2*math.pi*ns*yp/L)
        with np.errstate(divide='ignore',invalid='ignore'): M=(s[:,None]-s[None,:])/(math.pi*D)
        M[np.diag_indices_from(M)]=2*(1-yp/L)*np.cos(2*math.pi*ns*yp/L)
        return real(-M)   # prime term enters with a minus sign
    return real(A),B,L
def primes(n): return [int(p) for p in qw2.primes_upto(n)]
def lowest(EO): return min(eigh(EO[0],eigvals_only=True)[0],eigh(EO[1],eigvals_only=True)[0]), sum(int((eigh(M,eigvals_only=True)<-1e-9).sum()) for M in EO)
EPS=[1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3]
res={}
for l2 in (13,29,53):
    N=int(2*l2+40); (Ae,Ao),B,L=parts(l2,N)
    pp=[(p**m,math.log(p)*(p**m)**-0.5) for p in primes(l2) for m in range(1,60) if p**m<=l2]; pp.sort()
    cache={}
    def Bc(n):
        if n not in cache: cache[n]=B(math.log(n))
        return cache[n]
    def form(weights):
        E,O=Ae.copy(),Ao.copy()
        for n,a in weights:
            be,bo=Bc(n); E+=a*be; O+=a*bo
        return E,O
    base=lowest(form(pp)); pq=[p*q for i,p in enumerate(primes(l2)) for q in primes(l2)[i+1:] if p*q<=l2]
    row={'basis_N':N,'true_lowest':float(base[0]),'true_neg':base[1],'pq_count':len(pq),'coupling_pq':{},'coupling_leak':{},'noise':{}}
    rng=np.random.default_rng(l2)
    for eps in EPS:
        add=[(n,eps*math.log(n)*n**-0.5) for n in pq]; size_pq=sum(abs(a) for _,a in add)
        lo,ng=lowest(form(pp+add)); row['coupling_pq'][eps]=(float(lo),ng)
        leak=[]; dsz=0
        for i,(n,a) in enumerate(pp):
            if i+1<len(pp): leak+=[(n,(1-eps)*a),(pp[i+1][0],eps*a)]; dsz+=2*eps*a
            else: leak.append((n,a))
        lo2,ng2=lowest(form(leak)); row['coupling_leak'][eps]=(float(lo2),ng2)
        # equal-size independent noise, matched to the pq coupling size (or leak size if no pq products fit)
        target=size_pq if size_pq>0 else dsz; tot=sum(a for _,a in pp); outs=[]
        for sd in range(20):
            xi=rng.normal(size=len(pp)); c=target/np.sum(np.abs(xi)*[a for _,a in pp])
            outs.append(lowest(form([(n,a*(1+c*x)) for (n,a),x in zip(pp,xi)])))
        row['noise'][eps]=(float(np.median([o[0] for o in outs])),float(np.mean([o[0]< -1e-9 for o in outs])),float(target))
        print(l2,f"eps {eps:g}: pq {lo:.2e} ({ng} neg) | leak {lo2:.2e} ({ng2}) | noise median {row['noise'][eps][0]:.2e}, share broken {row['noise'][eps][1]:.2f} (size {target:.2e})",flush=True)
    res[l2]=row
    print(l2,'true primes lowest',base,'pq products in window:',pq,flush=True)
# (a) independence meter
t=np.linspace(1000,2000,20000); P=primes(100)[:25]; meter={}
for d in (0.5,0.25,0.1,0.0):
    X=np.array([np.log(np.abs(1-np.exp(-(0.5+d+1j*t)*math.log(p)))) for p in P]); C=np.corrcoef(X); np.fill_diagonal(C,0)
    meter[d]=float(np.abs(C).max()); print('delta',d,'largest |corr| between different primes',round(meter[d],4),'(chance ~',round(3/math.sqrt(len(t)),4),')')
json.dump({'form':{str(k):v for k,v in res.items()},'meter':meter},open('experiments/independence.json','w'),indent=1,default=str)
