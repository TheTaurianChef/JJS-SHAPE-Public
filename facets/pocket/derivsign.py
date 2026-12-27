import json
def fac(n):
    f=[]; p=2
    while p*p<=n:
        while n%p==0: f.append(p); n//=p
        p+=1
    if n>1: f.append(n)
    return f
res={}
for lo,hi in [(1000,2000),(10**6,2*10**6)]:
    z=int((2*lo)**(1/3)); sp=[p for p in range(5,z+1) if len(fac(p))==1]
    surv=[n for n in range(lo,hi) if n%6 in (1,5) and all(n%p for p in sp)]
    tie=0; maxshrink=0; rows=[]
    for n in surv:
        f=fac(n); lam=(-1)**len(f); D=sum(n//p for p in f)
        tie+= (D==1)==(lam==-1)
        if len(f)>1: maxshrink=max(maxshrink,D/n)
        if lo==1000 and len(rows)<12: rows.append((n,lam,D,'x'.join(map(str,f))))
    S=set(surv); pairs=[m for m in range(lo+1,hi-1) if m%6==0 and m-1 in S and m+1 in S]
    tw=sum(1 for m in pairs if len(fac(m-1))==1 and len(fac(m+1))==1)
    tw_by_D=sum(1 for m in pairs if sum((m-1)//p for p in fac(m-1))==1 and sum((m+1)//p for p in fac(m+1))==1)
    res[f'{lo}-{hi}']=dict(z=z,survivors=len(surv),tie=f'{tie}/{len(surv)}',max_shrink_products=maxshrink,bound_2_over_z=2/z,pairs=len(pairs),twins=tw,twins_by_D=tw_by_D,first=rows)
    print(lo,{k:v for k,v in res[f'{lo}-{hi}'].items() if k!='first'})
print(res['1000-2000']['first'])
json.dump(res,open('experiments/derivsign.json','w'),indent=1)
