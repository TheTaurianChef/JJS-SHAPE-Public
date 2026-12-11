import numpy as np, math, scipy.linalg as la
from fixedw import build
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy')); zt=Z[Z<120]
def analyse(D,Nref,w=0.05,tol=1e-9):
    D,L,Q,G,U,ph=build(Nref,w,D)
    gv,gV=la.eigh(G); k=gv>tol*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.T@Q@S); c=S@V[:,0]
    mid=(L.max()+L.min())/2
    t=np.linspace(5,120,23000); ph_hat=np.array([np.trapezoid(ph*np.exp(1j*tt*U),U) for tt in t])
    F=ph_hat*(np.exp(1j*np.outer(t,L-mid))@c)
    imfrac=np.linalg.norm(F.imag)/np.linalg.norm(F)    # 0 means the wave's transform is exactly real
    A=np.abs(F); rms=np.sqrt(np.mean(A**2))
    depth=[A[np.abs(t-g)<0.05].min()/rms for g in zt]
    # honest zeros: local minima of |F| that dip below 1% of rms
    mins=[i for i in range(1,len(t)-1) if A[i]<=A[i-1] and A[i]<=A[i+1] and A[i]<0.01*rms]
    zs=t[mins]; hit=sum(np.min(np.abs(zs-g))<=0.01 for g in zt) if len(zs) else 0
    extra=sum(np.min(np.abs(Z-z))>0.5 for z in zs)
    return len(D), imfrac, np.median(depth[:33]), hit, extra
M=2**4*3**3*5*7*11*13; dv=np.array([d for d in range(1,M+1) if M%d==0]); small=dv[dv*dv<M]
rows=[]
rows.append(('primorial divisors of 510,510 (mirror)',[d for d in range(1,510511) if 510510%d==0],510510))
rows.append(('integers 1 to 128 (no mirror)',list(range(1,129)),510510))
for s in range(3):
    r=np.random.default_rng(s); pick=r.choice(small,64,replace=False)
    rows.append((f'64 divisor pairs d, M/d of M (mirror, draw {s})',sorted(list(pick)+list(M//pick)),M))
    pick2=r.choice(dv,128,replace=False)
    rows.append((f'128 divisors of M, no pairing (draw {s})',sorted(pick2),M))
print(f'{"set":<46}{"bumps":>6}{"imag part":>10}{"depth":>9}{"zeros hit":>10}{"extra":>7}')
for name,D,Nr in rows:
    n,im,dep,hit,ex=analyse(np.array(D,float),Nr)
    print(f'{name:<46}{n:>6}{im:>10.1e}{dep:>9.4f}{hit:>10}{ex:>7}',flush=True)
print('M =',M,'with',len(dv),'divisors')
