import numpy as np, math, scipy.special as sp, scipy.linalg as la, sys
from weil import lam_mangoldt
w=float(sys.argv[2]) if len(sys.argv)>2 else 0.03
# bump phi(u)=cos^2(pi u/(2w)) on |u|<w
U=np.linspace(-w,w,2001); du=U[1]-U[0]; phi=np.cos(np.pi*U/(2*w))**2
wts=np.full(len(U),du); wts[0]=wts[-1]=du/2
def K(s):   # (phi*phi)(s), even, support |s|<2w
    s=abs(s)
    if s>=2*w: return 0.0
    v=np.linspace(-w,w-s,2001); f1=np.cos(np.pi*v/(2*w))**2; f2=np.cos(np.pi*(v+s)/(2*w))**2
    return np.trapezoid(f1*f2,v)
A=np.sum(wts*phi*np.exp(-U/2)); B=np.sum(wts*phi*np.exp(U/2))
t=np.arange(0.005,6000,0.01)
Phi=np.array([np.sum(wts*phi*np.exp(1j*tt*U)) for tt in t[::10]])  # coarse then interpolate
Phi=np.interp(t,t[::10],Phi.real)+1j*np.interp(t,t[::10],Phi.imag)
P2=np.abs(Phi)**2; rpsi=np.real(sp.psi(0.25+0.5j*t))
def build(N):
    ps=[p for p in range(2,N+1) if N%p==0 and all(p%q for q in range(2,p))]
    D=[d for d in range(1,N+1) if N%d==0]; L=np.log(D); m=len(D)
    Lam=lam_mangoldt(N+1)
    Q=np.zeros((m,m))
    for i in range(m):
        for j in range(m):
            dl=L[i]-L[j]
            pole=A*B*(D[i]**-0.5*D[j]**0.5+D[j]**-0.5*D[i]**0.5)
            gam=(1/math.pi)*np.sum(P2*np.cos(t*dl)*rpsi)*0.01
            lpi=-math.log(math.pi)*K(dl)
            prime=0.0
            for n in range(2,N+1):
                if Lam[n]==0: continue
                s=math.log(n)
                prime+=-2*Lam[n]/math.sqrt(n)*0.5*(K(s+dl)+K(s-dl))
            Q[i,j]=pole+gam+lpi+prime
    return D,Q
N=int(sys.argv[1])
D,Q=build(N)
L_=np.log(D); G=np.array([[K(a-b) for b in L_] for a in L_])
ev,V=la.eigh(Q,G)
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
Fz=np.array([np.sum(wts*phi*np.exp(1j*g*U)) for g in Z])
diag_zero=2*np.sum(np.abs(Fz)**2)
print(f'N={N}: {len(D)} sub-polygons; check Q[1,1]={Q[0,0]:.5f} vs zero-sum {diag_zero:.5f}')
print('  eigenvalues (per unit norm):',' '.join(f'{e:.4f}' for e in ev[:4]),'...',f'{ev[-1]:.4f}')
v=V[:,0]; print('  least-positive combination (sign by sub-polygon):',' '.join(f'{d}:{"+" if x>0 else "-"}' for d,x in zip(D,v)))
