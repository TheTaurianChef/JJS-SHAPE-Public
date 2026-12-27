import numpy as np, json, gzip
exec(open('experiments/trim.py').read().split('def Wmask')[0])
def run(zz,TT,mode,seed=None):
    r=np.random.default_rng(seed)
    def Wm(t,kref=None):
        out=np.empty(len(t)); kept=np.empty(len(t))
        for i,tt in enumerate(t):
            if mode=='all': k=np.ones(len(m),bool)
            else:
                d=np.mod(tt*dl[:-1]+np.pi,2*np.pi)-np.pi; k=np.r_[np.abs(d)<thr,True]
                if mode=='random': n=int(k.sum()); k=np.zeros(len(m),bool); k[r.choice(len(m),n,replace=False)]=True
            out[i]=(w[k]*np.cos(tt*sp[k])).sum()
        return out
    return auc(Wm(zz),Wm(TT))
res={}
for blk in ('1e6','1e8'):
    zz=np.loadtxt(gzip.open(f'data/highzeros/hz_{blk}.txt.gz'))[:,0]; zz=zz[:4000]
    TT=np.random.default_rng(7).uniform(zz.min(),zz.max(),8000)
    a_all=run(zz,TT,'all'); a_w=run(zz,TT,'wrapped'); rr=[run(zz,TT,'random',s) for s in range(20)]
    res[blk]=dict(all=a_all,wrapped=a_w,random_mean=float(np.mean(rr)),random_sd=float(np.std(rr)))
    z_=(a_w-np.mean(rr))/np.std(rr)
    print(f'block {blk}: keep all {a_all:.4f} | in-step trim {a_w:.4f} | random drop {np.mean(rr):.4f} +- {np.std(rr):.4f}  -> {z_:+.1f} spreads',flush=True)
json.dump(res,open('experiments/trim_fresh.json','w'),indent=1)
