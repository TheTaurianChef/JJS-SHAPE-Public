# Sunlight: North Stars built from the primes alone (Jason Viera Sr. & Claude, 25 Dec 2026)
# Zeros of S_N(s)=sum_{p<=N} log p p^-s/(1-p^-s) (the North Stars of the truncated Euler product), compared with where the
# true zeta zeros squeeze. No zeros or zeta values go into S_N.
import numpy as np, json, sys
from scipy.stats import spearmanr
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>20)&(Z<500)]
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return np.nonzero(s)[0]
def cramer(n,seed):
    r=np.random.default_rng(seed); k=np.arange(3,n+1); keep=r.random(len(k))<1/np.log(k)
    return np.concatenate([[2],k[keep]])
def stars(P,a,b):
    L=np.log(P.astype(float)); found=[]
    for x0 in np.linspace(0.52,1.4,9):
        for y0 in np.linspace(a,b,7)[1:-1]:
            s=complex(x0,y0)
            for _ in range(60):
                q=np.exp(-s*L); S=np.sum(L*q/(1-q)); dS=-np.sum(L*L*q/(1-q)**2)
                st=S/dS; s-=st
                if abs(st)<1e-11 or abs(s.imag)>1e4: break
            if abs(st)<1e-9 and a<s.imag<b and 0.5<s.real<3: found.append(s.real-0.5)
    return min(found) if found else None
mg=lambda t:2*np.pi/np.log(t/(2*np.pi))
gaps=np.array([(b-a)/mg((a+b)/2) for a,b in zip(Z[:-1],Z[1:])])
K=json.load(open('facets/pocket/knots.json')); true=np.array([np.nan if r['star'] is None else r['star'] for r in K])
def score(P,name):
    st=np.array([np.nan if (x:=stars(P,a,b)) is None else x for a,b in zip(Z[:-1],Z[1:])])
    ok=~np.isnan(st); g=gaps[ok]; s=st[ok]; k=max(1,len(g)//10)
    ov=len(set(np.argsort(g)[:k])&set(np.argsort(s)[:k]))
    both=ok&~np.isnan(true); rt=spearmanr(st[both],true[both])[0]
    print(f'{name:22s} stars in {ok.sum():3d}/{len(gaps)} gaps | rho(star,gap)={spearmanr(s,g)[0]:+.2f} | tightest10%: {ov}/{k} (chance ~{k*k/len(g):.1f}) | rho(vs true star)={rt:+.2f}',flush=True)
    return dict(name=name,n=int(ok.sum()),rho_gap=float(spearmanr(s,g)[0]),overlap=ov,k=k,rho_true=float(rt)),st
out=[]
for N in (100,1000,10000):
    r,st=score(primes(N),f'primes <= {N}'); out.append(r)
    if N==1000: np.save('facets/pocket/sunlight_stars.npy',st)
    for sd in (1,2,3): out.append(score(cramer(N,sd),f'  fake primes {N} #{sd}')[0])
json.dump(out,open('facets/pocket/sunlight.json','w'),indent=1)
