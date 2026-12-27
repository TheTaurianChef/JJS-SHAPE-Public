import numpy as np, json
exec(open('experiments/trim_fresh2.py').read().split("zz=np.loadtxt")[0])
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>2000)&(Z<20000)]
rng=np.random.default_rng(9); zz=np.sort(rng.choice(Z,1500,replace=False)); TT=rng.uniform(2000,20000,3000)
def run(mode,seed=None):
    r=np.random.default_rng(seed)
    def Wm(t):
        out=np.empty(len(t))
        for i,tt in enumerate(t):
            d=np.mod(tt*dl+np.pi,2*np.pi)-np.pi; f=np.r_[np.cos(d/2),1.0]
            if mode=='shuffle': f=r.permutation(f)
            if mode=='all': f=1.0
            out[i]=(w*f*np.cos(tt*sp)).sum()
        return out
    return auc(Wm(zz),Wm(TT))
res={'all':run('all'),'soft':run('soft')}; sh=[run('shuffle',s) for s in range(10)]
res['shuffle_mean'],res['shuffle_sd']=float(np.mean(sh)),float(np.std(sh))
print(f"keep all {res['all']:.4f} | soft in-step weight {res['soft']:.4f} | shuffled factors {res['shuffle_mean']:.4f} +- {res['shuffle_sd']:.4f} -> {(res['soft']-res['shuffle_mean'])/res['shuffle_sd']:+.1f} spreads")
json.dump(res,open('experiments/softstep.json','w'),indent=1)
