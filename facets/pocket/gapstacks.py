"""Jason: stack every gap by its value -- how many times each gap shows up (first 100 primes, and all primes below 1e9)."""
import numpy as np, json, collections
exec(open('experiments/twinshape.py').read().split('low=twins_in')[0])
def primes_in(lo,hi):
    base=int(hi**.5)+2; s=np.ones(base+1,bool); s[:2]=0
    for i in range(2,int(base**.5)+1):
        if s[i]: s[i*i::i]=0
    P=np.nonzero(s)[0]; seg=np.ones(hi-lo,bool)
    for p in P:
        st=max(p*p,((lo+p-1)//p)*p); seg[st-lo::p]=False
    if lo<2: seg[:2-lo]=False
    return np.nonzero(seg)[0]+lo
cnt=collections.Counter(); first={}; last=None
for k in range(10):
    pr=primes_in(k*10**8,(k+1)*10**8)
    if last is not None: pr=np.r_[last,pr]
    g=np.diff(pr); u,c=np.unique(g,return_counts=True)
    for gv,cv in zip(u,c): cnt[int(gv)]+=int(cv)
    for gv in u:
        if int(gv) not in first: first[int(gv)]=int(pr[np.argmax(g==gv)])
    last=pr[-1]
tot=sum(cnt.values())
print('gaps between primes below 1e9:',tot,'| largest gap:',max(cnt),'after',first[max(cnt)])
for gv in [1,2,4,6,8,10,12,14,18,30,36,60,90,100,200,210,282]:
    print(f'gap {gv:>3}: {cnt.get(gv,0):>11,} times ({100*cnt.get(gv,0)/tot:6.3f}%)   first after {first.get(gv,"-")}')
top=sorted(cnt.items(),key=lambda kv:-kv[1])[:6]; print('most common gaps:',top)
json.dump(dict(total=tot,counts={str(k):v for k,v in sorted(cnt.items())},first={str(k):v for k,v in sorted(first.items())}),open('experiments/gapstacks.json','w'),indent=1)
