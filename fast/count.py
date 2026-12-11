import numpy as np, math, scipy.linalg as la, itertools
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def RvM(T): return T/(2*math.pi)*np.log(T/(2*math.pi*math.e))+7/8
def engine(P,a=1.0,b=1.0,g=1.0):
    N=math.prod(P); D=[1]
    for p in P: D=D+[d*p for d in D]
    D=np.array(sorted(D)); m=len(D); idx={d:i for i,d in enumerate(D)}
    x=np.log(D)-0.5*math.log(N); xs=np.sign(x)*np.abs(x)**a; X=np.diag(xs)
    A=np.zeros((m,m)); V=np.zeros((m,m))
    for i,d in enumerate(D):
        for p in P:
            if d%p: j=idx[d*p]; h=1/(2*math.log(p))**b; A[i,j]+=h; A[j,i]-=h; V[i,j]=V[j,i]=-g*math.log(p)/math.sqrt(p)
    H=0.5*(X@(1j*A)+(1j*A)@X)+V
    E=la.eigvalsh(H); return np.sort(E[E>1e-9])
def score(E,k):
    E=E[:k]; g=Z[:k]; c=(E@g)/(E@E)          # best single scale
    s=c*E; sp=np.diff(g).mean()
    err=np.abs(s-g)/ (2*math.pi/np.log(g/(2*math.pi)))   # error in units of local zero spacing
    # crowding: spacing at top quarter / bottom quarter (zeros get closer: <1)
    q=k//4; crowd=np.diff(s[-q:]).mean()/np.diff(s[:q]).mean(); crowdZ=np.diff(g[-q:]).mean()/np.diff(g[:q]).mean()
    return np.median(err),crowd,crowdZ,c
P9=[2,3,5,7,11,13,17,19,23]
print('levels available and plain-engine fit, as the shape grows:')
for n in range(7,12):
    P=[2,3,5,7,11,13,17,19,23,29,31][:n]; E=engine(P); k=min(len(E),200)
    e,cr,cz,c=score(E,k)
    print(f'  {n} primes: {len(E)} positive levels; fit to first {k} zeros: typical miss {e:.1f} zero-spacings; top/bottom spacing ratio engine {cr:.2f} vs zeros {cz:.2f}')
print('dial search on 9 primes (position power a, hop power b, pull g), fit to first 100 zeros:')
best=[]
for a,b,g in itertools.product([0.5,1,1.5,2,3],[0,0.5,1,2],[0,1,3]):
    E=engine(P9,a,b,g)
    if len(E)<100: continue
    e,cr,cz,c=score(E,100); best.append((e,a,b,g,cr,cz))
best.sort()
for e,a,b,g,cr,cz in best[:6]: print(f'  a={a} b={b} g={g}: typical miss {e:.2f} spacings; spacing ratio {cr:.2f} vs zeros {cz:.2f}')
print('  worst:',[(round(x[0],1),x[1],x[2],x[3]) for x in best[-2:]])
np.save('best.npy',np.array(best[0][1:4]))
