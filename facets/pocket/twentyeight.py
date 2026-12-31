import numpy as np, json
N=10**8; s=np.ones(N+2,bool); s[:2]=False
for i in range(2,int((N+2)**.5)+1):
    if s[i]: s[i*i::i]=False
m=np.arange(6,N,6); tw=s[m-1]&s[m+1]
out={"twins":int(tw.sum())}
for nm,mask in [("m mult of 28 (84j)",m%28==0),("m mult of 7",m%7==0),("m mult of 4",m%4==0),("m mult of 12, not 7",(m%12==0)&(m%7!=0)),("all 6k",m>0)]:
    out[nm]=dict(middles=int(mask.sum()),twins=int((tw&mask).sum()),rate=float(tw[mask].mean()))
base=out["all 6k"]["rate"]
for k in list(out)[1:]: out[k]["vs_all"]=round(out[k]["rate"]/base,4)
out["predicted_7_boost_vs_all"]=round(1/(1-1/6*0+0)*(1.0)/(5/6*1.0) if False else 7/5/((5/7)*7/5+ (2/7)*0) ,4)
# pq+1 odd part with/without 28 | pq+1
L=10**4; P=np.flatnonzero(s[:L]); P=P[P>2]; I,J=np.triu_indices(len(P),1); n=P[I].astype(np.int64)*P[J]+1
v=n.copy()
while (v%2==0).any(): e=v%2==0; v[e]//=2
pr=s[v]
for nm,mask in [("28 | pq+1",n%28==0),("7 | pq+1",n%7==0),("7 does not divide pq+1",n%7!=0)]:
    vv=v[mask]; out["pq+1: "+nm]=dict(pairs=int(mask.sum()),odd_part_prime=float(pr[mask].mean()),mean_log=float(np.log(vv).mean()))
print(json.dumps(out,indent=1)); json.dump(out,open("experiments/twentyeight.json","w"),indent=1)
