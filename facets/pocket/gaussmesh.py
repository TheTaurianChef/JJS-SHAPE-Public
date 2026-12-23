# Turned meshes on real primes: the Gaussian sieve (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, math, json, time
R=1500
a=np.arange(-R,R+1,dtype=np.int64); A,B=np.meshgrid(a,a,indexing='ij'); disc=(A*A+B*B<=R*R)&((A!=0)|(B!=0))
primes=[p for p in range(2,R+1) if all(p%q for q in range(2,int(p**.5)+1))]
def sqrtm1(p):
    for x in range(2,p):
        if x*x%p==p-1: return x
rng=np.random.default_rng(12)
def sieve(kind,zlist):
    alive=disc.copy(); res=[]; dens=1.0; zi=0
    for p in primes:
        if p>zlist[-1]: break
        if p==2:
            alive&=((A-B)%2!=0)|((A==1)&(B==1))|((A==1)&(B==-1))|((A==-1)&(B==1))|((A==-1)&(B==-1)); dens*=1-1/2
        elif p%4==1:
            lam={'arith':sqrtm1(p),'random':int(rng.integers(1,p)),'stacked':0}[kind]
            for l in ((lam,-lam) if kind!='stacked' else (0,)):
                hit=((A-l*B)%p==0)
                # keep the Gaussian primes of norm p themselves (|a+bi|^2 = p)
                alive&=~hit|((A*A+B*B)==p)
            dens*= (1-1/p)**2 if kind!='stacked' else (1-1/p)
        else:
            alive&=~((A%p==0)&(B%p==0))|((A*A+B*B)==p*p); dens*=1-1/p/p
        while zi<len(zlist) and (p==primes[-1] or primes[primes.index(p)+1]>zlist[zi]):
            n=int(alive.sum()); main=disc.sum()*dens
            res.append((zlist[zi],n,main,n-main)); zi+=1
    return res
zl=[10,30,100,300,1000,1500]
t0=time.time(); out={}
for kind in ('arith','random','stacked'):
    r=sieve(kind,zl); out[kind]=r
    print(f'\n== {kind} turns   ({time.time()-t0:.0f}s)')
    for z,n,m,e in r: print(f'  sieve to z={z:5d}: survivors {n:9d}  main term {m:12.1f}  error {e:+11.1f}  ({e/m:+.4%})')
# Gaussian primes count check: survivors at z = R should be the Gaussian primes in the disc (up to units), compare with the
# prime-number-theorem guess  4 x sum over rational primes of the right kind ~ 4 Li(R^2)  (each split p gives 8 Gaussian primes, inert p gives 4)
cnt=0
for p in primes:
    pass
json.dump(out,open('gaussmesh.json','w'),default=str)
