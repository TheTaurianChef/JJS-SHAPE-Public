import numpy as np, scipy.linalg as la, json
from weil import matrices, lam_mangoldt
import weil
N=4
out=[]
for a in [1.0,1.5,2.0,2.3,2.6,2.7,3.0,3.4]:
    Q,C0,parts=matrices(a,N)
    ev,V=la.eigh(Q,C0); x=V[:,0]
    inf=float(x@(parts['P']+parts['G'])@x - np.log(np.pi)*x@C0@x)
    # per-prime contributions
    Lam=lam_mangoldt(int(np.exp(a))+1); ks=np.arange(1,N+1); per={}
    for n in range(2,len(Lam)):
        if Lam[n]==0 or np.log(n)>=a: continue
        s=np.log(n); M=4001; v=np.linspace(-a/2,a/2-s,M); dv=v[1]-v[0]; wv=np.full(M,dv); wv[0]=wv[-1]=dv/2
        f1=np.array([np.sin(np.pi*k*(v+a/2)/a) for k in ks]); f2=np.array([np.sin(np.pi*k*(v+s+a/2)/a) for k in ks])
        c=(f1*wv)@f2.T; val=float(x@(-2*Lam[n]/np.sqrt(n)*0.5*(c+c.T))@x)
        p=next(q for q in range(2,n+1) if n%q==0)
        per[p]=per.get(p,0)+val
    out.append(dict(a=a,emax=float(np.exp(a)),lam=float(ev[0]),inf=inf,primes={str(k):v for k,v in per.items()}))
    print(f"a={a} (n<{np.exp(a):.1f}) min={ev[0]:.3e} inf={inf:+.5f} primes="+", ".join(f"{k}:{v:+.5f}" for k,v in per.items()))
json.dump(out,open('scan.json','w'))
