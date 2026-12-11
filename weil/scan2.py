import numpy as np, scipy.linalg as la, json
from weil import matrices, lam_mangoldt, Fhat
Z=np.load('zeros.npy')
N=4; out=[]
for a in [3.4,4.0,4.6,5.3,6.0,6.9]:
    Q,C0,parts=matrices(a,N)
    F=np.array([Fhat(k,a,Z) for k in range(1,N+1)]); Qz=2*np.real(F@F.conj().T)
    err=np.abs(Q-Qz).max()
    ev,V=la.eigh(Q,C0); x=V[:,0]
    inf=float(x@(parts['P']+parts['G'])@x - np.log(np.pi)*x@C0@x)
    Lam=lam_mangoldt(int(np.exp(a))+1); ks=np.arange(1,N+1); wheel=0; rest=0
    for n in range(2,len(Lam)):
        if Lam[n]==0 or np.log(n)>=a: continue
        s=np.log(n); M=4001; v=np.linspace(-a/2,a/2-s,M); dv=v[1]-v[0]; wv=np.full(M,dv); wv[0]=wv[-1]=dv/2
        f1=np.array([np.sin(np.pi*k*(v+a/2)/a) for k in ks]); f2=np.array([np.sin(np.pi*k*(v+s+a/2)/a) for k in ks])
        c=(f1*wv)@f2.T; val=float(x@(-2*Lam[n]/np.sqrt(n)*0.5*(c+c.T))@x)
        p=next(q for q in range(2,n+1) if n%q==0)
        if p<=7: wheel+=val
        else: rest+=val
    tot=wheel+rest
    out.append(dict(a=a,upto=int(np.exp(a)),lam=float(ev[0]),inf=inf,wheel=wheel,rest=rest,share=rest/tot*100,err=float(err)))
    print(f"a={a} n<={int(np.exp(a))} min={ev[0]:.2e} err={err:.1e} inf={inf:+.4f} wheel={wheel:+.4f} 11up={rest:+.4f} share11={rest/tot*100:.2f}%")
json.dump(out,open('scan2.json','w'))
