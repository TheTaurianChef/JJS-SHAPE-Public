import numpy as np, json
x=10**7; X2=2*x
spf=np.zeros(X2+1,np.int32)
for i in range(2,int(X2**.5)+1):
    if spf[i]==0: spf[i*i::i]=np.where(spf[i*i::i]==0,i,spf[i*i::i])
n=np.arange(x,X2); n=n[(n%6==1)|(n%6==5)]
res={}
for name,z in [('cube root',int(round(X2**(1/3)))),('fourth root',int(X2**0.25))]:
    sp=[p for p in range(5,z+1) if spf[p]==0]
    alive=np.ones(len(n),bool)
    for p in sp: alive&=(n%p!=0)
    S=n[alive]; lo=z; hi=x**0.4
    cnt=dict(prime=0,two_lopsided_movable=0,two_lopsided_stuck=0,two_balanced=0,three=0,three_movable=0,other=0)
    balset=0
    for v in S:
        f=[]; m=int(v)
        while m>1:
            p=int(spf[m]) or m; f.append(p); m//=p
        if len(f)==1: cnt['prime']+=1
        elif len(f)==2:
            a=min(f)
            if a>x**0.45: cnt['two_balanced']+=1
            elif lo<=a<=hi: cnt['two_lopsided_movable']+=1
            else: cnt['two_lopsided_stuck']+=1
        elif len(f)==3:
            cnt['three']+=1; cnt['three_movable']+= any(lo<=q<=hi for q in f) or any(lo<=f[i]*f[j]<=hi for i in range(3) for j in range(i+1,3))
        else: cnt['other']+=1
    tot=len(S); cnt['survivors']=tot; cnt['z']=z
    cnt['stuck_share']=(cnt['two_balanced']+cnt['two_lopsided_stuck']+(cnt['three']-cnt['three_movable']))/tot
    cnt['prime_share']=cnt['prime']/tot
    res[name]=cnt; print(name,cnt,flush=True)
json.dump(res,open('experiments/fourthroot.json','w'),indent=1)
