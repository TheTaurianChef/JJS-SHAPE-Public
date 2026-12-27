"""Jason Viera Sr.'s hybrid tensor: primes' pieces f_p(s) = p^-s mixed with their neighbours, layer on layer, with a fixed
resonance kernel. Readout B(s) = D(s) + chi(s) D(1-s) keeps zeta's functional equation, so its zeros on the line (sign
changes of the real Z_B) can be compared with all its zeros in the strip (argument principle). Plan: notes/2026-12-26-tensor.md."""
import numpy as np, json, sys
from scipy.special import loggamma
import mpmath as mp
N=49; T1,T2=14500.0,16000.0
LOCATE=True
import warnings; warnings.filterwarnings('ignore')
P=np.array([p for p in range(2,N+1) if all(p%q for q in range(2,int(p**.5)+1))]); LP=np.log(P); k=len(P)
fac=[]
for n in range(1,N+1):
    m=n; f=[]
    for i,p in enumerate(P):
        a=0
        while m%p==0: m//=p; a+=1
        if a: f.append((i,a))
    fac.append(f)
def kernel(kind,seed=0):
    d=np.abs(P[:,None]-P[None,:]).astype(float)
    if kind=='res': K=np.exp(-d/2)
    elif kind=='far': K=np.exp(-(50-d)/2)
    else: K=np.random.default_rng(seed).uniform(size=(k,k))
    np.fill_diagonal(K,0); return K/K.sum(1,keepdims=True)
def Mmat(kind,lam,L,seed=0):
    if lam==0: return np.eye(k)
    M=(1-lam)*np.eye(k)+lam*kernel(kind,seed); return np.linalg.matrix_power(M,L)
def D(s,M):
    f0=np.exp(-np.outer(LP,s))            # k x len(s)
    f=M@f0
    out=np.zeros(len(s),complex)
    for fl in fac:
        term=np.ones(len(s),complex)
        for i,a in fl: term*=f[i]**a
        out+=term
    return out
def chi(s): return np.exp((s-0.5)*np.log(np.pi)+loggamma((1-s)/2)-loggamma(s/2))
def B(s,M): return D(s,M)+chi(s)*D(1-s,M)
def theta(t): return np.imag(loggamma(0.25+0.5j*t))-0.5*t*np.log(np.pi)
def online(M,step=0.005):
    t=np.arange(T1,T2,step); Z=np.real(np.exp(1j*theta(t))*B(0.5+1j*t,M))
    i=np.nonzero(np.sign(Z[:-1])!=np.sign(Z[1:]))[0]
    z=t[i]-Z[i]*step/(Z[i+1]-Z[i]); return z
def winding(M,w=1.0,step=0.004):
    tv=np.arange(T1,T2+step/2,step); sv=np.arange(0.5-w,0.5+w+step/2,step/4)
    path=np.concatenate([ (0.5+w)+1j*tv, sv[::-1]+1j*T2, (0.5-w)+1j*tv[::-1], sv+1j*T1 ])
    v=B(path,M); ph=np.unwrap(np.angle(v)); return int(round((ph[-1]-ph[0])/(2*np.pi)))
def offline_locate(M,w=0.45):
    # |B| minima just left of the line (zeros pair up as s, 1-conj(s)), searched in chunks, then Newton
    from scipy.ndimage import minimum_filter
    out=[]; sg=np.arange(0.5-w,0.495,0.01)
    for c0 in np.arange(T1,T2,50.0):
        tg=np.arange(c0,min(c0+50.0,T2),0.01); S=sg[:,None]+1j*tg[None,:]
        A=np.abs(B(S.ravel(),M)).reshape(S.shape)
        loc=(A==minimum_filter(A,size=7))
        for a,b in zip(*np.nonzero(loc)):
            z=S[a,b]
            for _ in range(40):
                h=1e-6; f=B(np.array([z]),M)[0]; df=(B(np.array([z+h]),M)[0]-B(np.array([z-h]),M)[0])/(2*h)
                if df==0: break
                z=z-f/df
            if abs(B(np.array([z]),M)[0])<1e-8 and 1e-4<0.5-z.real<w+0.05 and T1<z.imag<T2:
                if not any(abs(z-o)<1e-4 for o in out): out.append(z)
    return out
def zeta_zeros():
    mp.mp.dps=20
    t=np.arange(T1,T2,0.05); Z=np.array([float(mp.siegelz(x)) for x in t])
    i=np.nonzero(np.sign(Z[:-1])!=np.sign(Z[1:]))[0]; zs=[]
    for j in i:
        a,b=t[j],t[j+1]; fa,fb=Z[j],Z[j+1]
        for _ in range(40):
            c=b-fb*(b-a)/(fb-fa); fc=float(mp.siegelz(c))
            if np.sign(fc)==np.sign(fb): b,fb=c,fc; fa/=2
            else: a,fa,b,fb=b,fb,c,fc
            if abs(b-a)<1e-9: break
        zs.append(c)
    return np.array(zs)
def run(M,zz,locate=True):
    on=online(M); tot=winding(M); off=tot-len(on)
    res=dict(total=tot,online=len(on),offline=off,offline_share=off/max(tot,1))
    d=np.abs(on[:,None]-zz[None,:]).min(1); res['match_mean']=float(d.mean()); res['match_frac_within_0.05']=float((d<0.05).mean())
    if locate and off>0 and LOCATE:
        L=offline_locate(M); res['offline_found']=len(L)*2
        res['offline_mean_dist']=float(np.mean([abs(z.real-0.5) for z in L])) if L else None
    return res
if __name__=='__main__':
    import time; t0=time.time()
    zz=np.loadtxt('data/zeros_14400_2000.txt',usecols=0)  # computed with experiments/rs.c (Riemann-Siegel, checked complete)
    np.save('/tmp/zz_tensor.npy',zz); print('zeta zeros in range:',len(zz),'(%.0fs)'%(time.time()-t0),flush=True)
    R={'zeta_zeros':len(zz)}
    R['unmixed']=run(np.eye(k),zz); print('unmixed',R['unmixed'],flush=True)
    for kind in ('res','rand','far'):
        for lam in (0.25,0.5,1.0):
            for L in (1,2,3,4):
                if kind=='rand':
                    rs=[run(Mmat('rand',lam,L,seed),zz,locate=False) for seed in range(3)]
                    r={key:float(np.mean([x[key] for x in rs])) for key in rs[0]}
                else: r=run(Mmat(kind,lam,L),zz,locate=(L in (2,4)))
                R[f'{kind}_lam{lam}_L{L}']=r
                print(kind,lam,L,{a:(round(b,4) if isinstance(b,float) else b) for a,b in r.items()},'%.0fs'%(time.time()-t0),flush=True)
    json.dump(R,open('experiments/tensor.json','w'),indent=1,default=float)
