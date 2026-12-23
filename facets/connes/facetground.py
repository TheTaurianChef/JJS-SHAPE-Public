# The facet ground state: Connes' pinning tuned to height T (Jason Viera Sr. & Claude, 23 Dec 2026)
import sys, math, json, time, numpy as np, scipy.linalg as la
sys.path.insert(0,'..'); import pside, zside
Zall=np.array(zside.Z)
def build(P,m,T):
    L=0.5*math.log(P); w=2*L/(m+1); x=np.linspace(-L+w,L-w,m)
    Q,G=pside.build(x,w,T); ev,V=la.eigh(Q,G); return x,w,ev,V
def F(x,w,c,t,T):
    zs=1j*np.asarray(t); M=np.exp(np.outer(x,zs))*zside.bhat(zs,w,T)[None,:]; return c@M
def zeros_near(x,w,c,T,half=6):
    t=np.linspace(max(0.5,T-half-2),T+half+2,40000); f=F(x,w,c,t,T)
    ph=np.angle(f[np.argmax(abs(f))]); R=np.real(f*np.exp(-1j*ph)); I=np.imag(f*np.exp(-1j*ph))
    s=np.nonzero(np.sign(R[:-1])!=np.sign(R[1:]))[0]
    zz=np.array([t[k]-R[k]*(t[k+1]-t[k])/(R[k+1]-R[k]) for k in s])
    return zz, float(np.max(abs(I))/np.max(abs(R)))
def score(zz,T,half=6):
    zt=Zall[(Zall>T-half)&(Zall<T+half)] if T>0 else Zall[:6]
    if len(zz)==0 or len(zt)==0: return None
    err=np.array([np.min(abs(zz-z)) for z in zt])
    inwin=zz[(zz>(T-half if T>0 else 10))&(zz<(T+half if T>0 else 40))]
    sp=np.median(np.diff(np.sort(zz))) if len(zz)>2 else 1.0
    return dict(n_zeta=len(zt),n_tr=int(len(inwin)),median=float(np.median(err)),worst=float(err.max()),chance=float(sp/4))
out=[]; t0=time.time(); rng=np.random.default_rng(1)
for T in (0,100,300,1000):
    for P in (97,401,1009,3001):
        m=64
        try: x,w,ev,V=build(P,m,T)
        except Exception as ex: print('fail',T,P,ex); continue
        row=dict(T=T,P=P,ev0=float(ev[0]),ev1=float(ev[1]))
        for name,c in (('ground',V[:,0]),('second',V[:,1]),('random',V@rng.standard_normal(m))):
            zz,imr=zeros_near(x,w,c,T); s=score(zz,T); row[name]=s; row[name+'_imag']=imr
        out.append(row)
        g=row['ground'];s2=row['second'];r=row['random']
        print(f"T={T:5d} P={P:5d} ({time.time()-t0:3.0f}s) eig {ev[0]:+.1e} | ground: zeta zeros {g['n_zeta']}, transform zeros {g['n_tr']}, median {g['median']:.3f} worst {g['worst']:.3f} chance {g['chance']:.3f} | 2nd median {s2['median']:.3f} | random {r['median']:.3f} | imag/real {row['ground_imag']:.1e}",flush=True)
json.dump(out,open('facetground.json','w'),indent=1)
