import numpy as np, scipy.special as sp, scipy.linalg as la, json, sys
def lam_mangoldt(N):
    L=np.zeros(N+1)
    for p in range(2,N+1):
        if all(p%q for q in range(2,int(p**.5)+1)):
            pk=p
            while pk<=N: L[pk]=np.log(p); pk*=p
    return L
def E(x,a):
    # (e^{i x a}-1)/(i x), stable
    x=np.asarray(x,dtype=float); out=np.empty(x.shape,dtype=complex)
    small=np.abs(x*a)<1e-6
    out[small]=a+1j*x[small]*a*a/2
    xs=x[~small]; out[~small]=(np.exp(1j*xs*a)-1)/(1j*xs)
    return out
def Fhat(k,a,t):
    # f_k(u)=sin(pi k (u+a/2)/a) on [-a/2,a/2]; F(t)=int f e^{itu} du (t may be complex for pole term handled separately)
    w=np.pi*k/a
    I=(E(t+w,a)-E(t-w,a))/(2j)
    return np.exp(-1j*t*a/2)*I
def matrices(a,N,Tmax=4000.0,dt=0.01):
    ks=np.arange(1,N+1)
    t=np.arange(dt/2,Tmax,dt)
    F=np.array([Fhat(k,a,t) for k in ks])          # N x T
    rpsi=np.real(sp.psi(0.25+0.5j*t))
    G=(1/np.pi)*np.real((F*rpsi)@F.conj().T)*dt     # gamma term (1/2pi over R = 1/pi over t>0)
    # u grid
    U=8001; u=np.linspace(-a/2,a/2,U); du=u[1]-u[0]
    f=np.array([np.sin(np.pi*k*(u+a/2)/a) for k in ks])
    wts=np.full(U,du); wts[0]=wts[-1]=du/2
    C0=(f*wts)@f.T                                   # c(0) = int f_j f_k
    am=(f*wts)@np.exp(-u/2); ap=(f*wts)@np.exp(u/2)
    P=np.outer(am,ap)+np.outer(ap,am)                 # h(i/2)+h(-i/2)
    Lam=lam_mangoldt(int(np.exp(a))+1)
    R=np.zeros((N,N))
    for n in range(2,len(Lam)):
        if Lam[n]==0: continue
        s=np.log(n)
        if s>=a: continue
        # c_jk(s)=int f_j(v) f_k(v+s) dv
        M=4001; v=np.linspace(-a/2,a/2-s,M); dv=v[1]-v[0]
        wv=np.full(M,dv); wv[0]=wv[-1]=dv/2
        f1=np.array([np.sin(np.pi*k*(v+a/2)/a) for k in ks]); f2=np.array([np.sin(np.pi*k*(v+s+a/2)/a) for k in ks])
        cjk=(f1*wv)@f2.T
        R+= -2*Lam[n]/np.sqrt(n)*0.5*(cjk+cjk.T)
    Q=P - np.log(np.pi)*C0 + G + R
    return Q,C0,dict(P=P,G=G,R=R)
if __name__=='__main__':
    a=float(sys.argv[1]); N=int(sys.argv[2])
    Q,C0,parts=matrices(a,N)
    ev=la.eigh(Q,C0,eigvals_only=True)
    print(a,N,ev[:4])
