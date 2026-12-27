import numpy as np, json, sys
src=open('experiments/trim_fresh2.py').read().split("zz=np.loadtxt")[0]
exec(src)
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>2000)&(Z<20000)]
rng=np.random.default_rng(9); zz=np.sort(rng.choice(Z,1500,replace=False)); TT=rng.uniform(2000,20000,3000)
M_all,W_all=m.copy(),w.copy()
res={}
for name,cap in (('406 gears (p<30,000)',30000),('14,810 gears (p<2,000,000)',2e6)):
    k0=np.sqrt(M_all**2)<=cap+1; mm,ww=M_all[k0],W_all[k0]; spp=np.log(mm); dll=np.diff(np.log(mm))
    def run(mode,seed=None):
        r=np.random.default_rng(seed)
        def Wm(t):
            out=np.empty(len(t))
            for i,tt in enumerate(t):
                if mode=='all': k=slice(None)
                else:
                    d=np.mod(tt*dll+np.pi,2*np.pi)-np.pi; kk=np.r_[np.abs(d)<thr,True]
                    if mode=='random': n=int(kk.sum()); kk=np.zeros(len(mm),bool); kk[r.choice(len(mm),n,replace=False)]=True
                    k=kk
                out[i]=(ww[k]*np.cos(tt*spp[k])).sum()
            return out
        return auc(Wm(zz),Wm(TT))
    a_all=run('all'); row={'all':a_all}
    if a_all>0.55:
        a_w=run('wrapped'); rr=[run('random',s) for s in range(10)]
        row.update(wrapped=a_w,random_mean=float(np.mean(rr)),random_sd=float(np.std(rr)))
        print(f'{name}: keep all {a_all:.4f} | in-step trim {a_w:.4f} | random drop {np.mean(rr):.4f} +- {np.std(rr):.4f} -> {(a_w-np.mean(rr))/np.std(rr):+.1f} spreads',flush=True)
    else: print(f'{name}: keep all {a_all:.4f} -- deaf, untestable',flush=True)
    res[name]=row
json.dump(res,open('experiments/trim_fresh3.json','w'),indent=1)
