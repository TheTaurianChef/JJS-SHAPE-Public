import numpy as np, json
src=open('experiments/fingerprint.py').read().split("res={}")[0]
src=src.replace("X=12000","X=12100"); exec(src)
D=dens(Z)  # D[i] at n[i]=i+2
def Dn(k): return D[k-2]
isp=lambda k: k>1 and all(k%d for d in range(2,int(k**.5)+1))
M=np.arange(6,12001,6); score=np.array([Dn(m-1)*Dn(m+1) for m in M]); twin=np.array([isp(m-1) and isp(m+1) for m in M])
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float((r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
res={'map AUC':{}}
for lo,hi in [(100,1000),(1000,3000),(3000,6000),(6000,12000)]:
    k=(M>=lo)&(M<hi); res['map AUC'][f'{lo}-{hi}']=auc(score[k&twin],score[k&~twin])
# threshold tuned on n<1000: maximise accuracy
tr=M<1000; ths=np.quantile(score[tr],np.linspace(0.5,0.99,200)); acc=[np.mean((score[tr]>t)==twin[tr]) for t in ths]; th=ths[int(np.argmax(acc))]
res['threshold']=float(th)
rng=np.random.default_rng(2)
for lo,hi in [(1000,6000),(6000,12000)]:
    idx=np.flatnonzero(twin&(M>=lo)&(M<hi)); hits=0; rh=0; tot=0
    rate=np.mean(score[(M>=lo)&(M<hi)]>th)
    for i in idx:
        nxt=np.flatnonzero(twin[i+1:]); 
        if len(nxt)==0: continue
        true=i+1+nxt[0]; tot+=1
        cand=np.flatnonzero(score[i+1:]>th); pred=i+1+cand[0] if len(cand) else -1
        hits+=pred==true
        j=i+1
        while j<len(M) and rng.random()>rate: j+=1
        rh+=j==true
    res[f'walk {lo}-{hi}']=dict(twins=tot,hits=int(hits),random_hits=int(rh),hit_rate=hits/tot,random_rate=rh/tot)
for k,v in res.items(): print(k,v)
json.dump(res,open('experiments/twinmap.json','w'),indent=1)
np.save('experiments/twinmap_score.npy',np.c_[M,score,twin])
