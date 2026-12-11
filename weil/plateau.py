import numpy as np, math, scipy.linalg as la, sys, time
import fixedw
from fixedw import build, smallest
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def plateau(a):
    def f(z):
        z=np.abs(np.asarray(z,float)); out=np.where(z<=a,1.0,np.cos(np.pi*(z-a)/(2*(1-a)))**2); return np.where(z>=1,0.0,out)
    return f
shapes={'cos^2':None,'cos^1':'cos1','plateau 0.3':plateau(0.3),'plateau 0.5':plateau(0.5),'plateau 0.7':plateau(0.7),'plateau 0.85':plateau(0.85)}
if __name__=="__main__":
    Ns=[int(a) for a in sys.argv[2].split(',')]; pick=sys.argv[1].split(',')
    for name in pick:
        pr=shapes[name]
        if pr=='cos1': fixedw.PROFILE=None; fixedw.POW=1
        elif pr is None: fixedw.PROFILE=None; fixedw.POW=2
        else: fixedw.PROFILE=pr
        row=[]
        for N in Ns:
            t=time.time(); w=0.5/math.log(N); D0=[d for d in range(1,N+1) if N%d==0]
            D,L,Q,G,U,ph=build(N,w,D0); m=len(D); idx={int(d):i for i,d in enumerate(D)}
            R=np.zeros((m,m))
            for i,d in enumerate(D.astype(int)): R[i,idx[N//d]]=1
            vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
            Phi=lambda s: np.trapezoid(ph*np.exp(1j*s*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
            F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
            row.append(f'{N}: {smallest(Q,G,E)[0]:.3e} (bad zero {smallest(Q+F,G,E)[0]:+.2f})')
        print(f'{name:<12}',' | '.join(row),flush=True)
