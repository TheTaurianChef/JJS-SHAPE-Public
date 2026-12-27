"""Shape of the twin primes (Jason): count vs Hardy-Littlewood, rescaled gaps at several heights, and a forecast checked up to 1e9."""
import numpy as np, json
from math import log
from scipy.integrate import quad
C2=0.6601618158468696
def HL(x): return 2*C2*quad(lambda t:1/log(t)**2,2,x,limit=200)[0]
def twins_in(lo,hi):
    # segmented sieve for [lo,hi)
    base=int(hi**.5)+2; s=np.ones(base+1,bool); s[:2]=0
    for i in range(2,int(base**.5)+1):
        if s[i]: s[i*i::i]=0
    P=np.nonzero(s)[0]; seg=np.ones(hi-lo,bool)
    for p in P:
        st=max(p*p,((lo+p-1)//p)*p); seg[st-lo::p]=False
    if lo<2: seg[:2-lo]=False
    pr=np.nonzero(seg)[0]+lo; return pr[:-1][np.diff(pr)==2]
low=twins_in(0,10**8)                               # lower members of twin pairs below 1e8
out={'count':{}, 'forecast':{}}
for x in (10**3,10**4,10**5,10**6,10**7,10**8):
    n=int((low+2<x).sum()); out['count'][x]=(n,HL(x)); print(f'up to {x:>11,}: twin pairs {n:>9,}   Hardy-Littlewood {HL(x):>11,.0f}   ratio {n/HL(x):.4f}')
# rescaled gaps at several heights
gaps={}
for lo,hi in ((10**4,10**5),(10**6,10**7),(5*10**7,10**8)):
    sel=low[(low>=lo)&(low<hi)]; g=np.diff(sel).astype(float); mid=sel[:-1]+1
    g=g/(np.log(mid)**2/(2*C2)); gaps[f'{lo}-{hi}']=g
    print(f'gaps {lo:,}-{hi:,}: n={len(g):,} mean {g.mean():.3f}  share<0.25 {np.mean(g<.25):.3f} (exponential: {1-np.exp(-.25):.3f})  sd {g.std():.3f}')
# forecast for 1e8..1e9 in 4 blocks, then check
for lo,hi in ((10**8,2*10**8),(4*10**8,5*10**8),(9*10**8,10**9)):
    pred=HL(hi)-HL(lo); act=len(twins_in(lo,hi+2)); out['forecast'][f'{lo}-{hi}']=(pred,act)
    print(f'forecast {lo:,}-{hi:,}: predicted {pred:,.0f}  counted {act:,}  off by {100*(act-pred)/pred:+.2f}%')
np.save('/tmp/twin_gaps.npy',np.array([gaps[k] for k in gaps],dtype=object),allow_pickle=True)
json.dump({'count':{str(k):v for k,v in out['count'].items()},'forecast':out['forecast']},open('experiments/twinshape.json','w'),indent=1)
