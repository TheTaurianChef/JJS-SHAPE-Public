"""Twin primes vs lonely primes as zero-hearing wheels (Jason Viera Sr.: twins are gears that pull zeros onto the line)."""
import numpy as np, json
z=np.load('data/zeros1500.npy'); z=z[z>20]; rng=np.random.default_rng(12)
T=rng.uniform(z.min(),z.max(),20000)
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return s
S=primes(30002); P=np.nonzero(S)[0]; import sys
PMIN=int(sys.argv[1]) if len(sys.argv)>1 else 5
P=P[(P>=PMIN)&(P<=30000)]
twin=np.array([p for p in P if S[p-2] or S[p+2]]); lone=np.array([p for p in P if not (S[p-2] or S[p+2])])
# size-matched lonely set: for each twin prime, the nearest unused lonely prime
used=np.zeros(len(lone),bool); match=[]
for p in twin:
    i=np.searchsorted(lone,p); free=np.nonzero(~used)[0]; cand=free[np.argsort(np.abs(lone[free]-p))[:1]]
    j=min(cand,key=lambda j:abs(lone[j]-p)); used[j]=True; match.append(lone[j])
match=np.array(sorted(match))
def wheel(t,ps):
    ps=ps.astype(float); w=np.log(ps)*ps**-.5; out=np.zeros(len(t))
    for k in range(0,len(ps),500): out+=(w[k:k+500]*np.cos(np.outer(t,np.log(ps[k:k+500])))).sum(1)
    return out
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
def score(ps):
    a,b=wheel(z,ps),wheel(T,ps); res={'all':auc(a,b)}
    for lo,hi in ((20,500),(500,1000),(1000,1500),(1500,1981)):
        m=(z>=lo)&(z<hi); n=(T>=lo)&(T<hi); res[f'{lo}-{hi}']=auc(a[m],b[n])
    return res
R={'n_twin':int(len(twin)),'twin':score(twin),'lonely_matched':score(match)}
# random size-matched subsets: for each twin prime pick a random prime of similar size (any kind)
rs=[]
for k in range(40):
    sub=[]
    for p in twin:
        i=np.searchsorted(P,p); j=int(np.clip(i+rng.integers(-3,4),0,len(P)-1)); sub.append(P[j])
    rs.append(score(np.array(sub))['all'])
R['random_mean'],R['random_sd']=float(np.mean(rs)),float(np.std(rs))
print('twin primes used:',len(twin),'| mean size twin',int(twin.mean()),'lonely',int(match.mean()))
for k in ('twin','lonely_matched'): print(k,{a:round(b,4) for a,b in R[k].items()})
print('random size-matched subsets: %.4f +- %.4f'%(R['random_mean'],R['random_sd']))
R['pmin']=PMIN; R['match_err_max']=int(np.max(np.abs(np.sort(match)-np.sort(twin)))); print('largest size mismatch',R['match_err_max'])
json.dump(R,open(f'experiments/twins_min{PMIN}.json','w'),indent=1)
