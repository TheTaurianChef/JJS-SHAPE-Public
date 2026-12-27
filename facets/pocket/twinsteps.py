"""Can the step to the next twin pair be read off the previous step? Twin pairs up to 1e9."""
import numpy as np, json
from math import log
exec(open('experiments/twinshape.py').read().split('low=twins_in')[0])
low=np.concatenate([twins_in(k*10**8,(k+1)*10**8+2) for k in range(10)]); low=np.unique(low[low<10**9])
g=np.diff(low).astype(float); mid=low[:-1]+1; scale=np.log(mid)**2/(2*C2); r=g/scale
print('twin pairs below 1e9:',len(low))
c_raw=np.corrcoef(g[:-1],g[1:])[0,1]; c_res=np.corrcoef(r[:-1],r[1:])[0,1]
rng=np.random.default_rng(3)
sh=[]; 
for _ in range(50):
    rs=r.copy(); blocks=np.array_split(np.arange(len(rs)),200)
    for b in blocks: rs[b]=rng.permutation(rs[b])
    sh.append(np.corrcoef(rs[:-1],rs[1:])[0,1])
print(f'consecutive-gap correlation: raw {c_raw:.4f}, rescaled {c_res:.4f}; shuffled null {np.mean(sh):.4f} +- {np.std(sh):.4f}')
ratio=g[1:]/g[:-1]; print('ratio next/last: median %.2f; share within 10%% of 1: %.3f'%(np.median(ratio),np.mean(abs(ratio-1)<.1)))
# forecast skill: bins of previous rescaled gap -> mean next rescaled gap (train below 5e8, test above)
tr=low[:-2]<5*10**8; prev,nxt=r[:-1],r[1:]
bins=np.quantile(prev[tr],np.linspace(0,1,21)); idx=np.clip(np.searchsorted(bins,prev)-1,0,19)
cm=np.array([nxt[tr][idx[tr]==k].mean() for k in range(20)])
te=~tr; pred=cm[idx[te]]; base=np.full(te.sum(),nxt[tr].mean())
mse=lambda a: np.mean((nxt[te]-a)**2); skill=1-mse(pred)/mse(base)
print(f'forecast skill (1 = perfect, 0 = no better than average): {skill:.4f}')
# mod-30 structure: next gap mod 30 given previous gap mod 30 (the wheel)
tab={}
for a,b in zip(g[:-1]%30,g[1:]%30): tab[(int(a),int(b))]=tab.get((int(a),int(b)),0)+1
print('gaps mod 30 seen:',sorted(set(int(x) for x in g%30)))
json.dump(dict(n_pairs=int(len(low)),corr_raw=c_raw,corr_rescaled=c_res,null=[float(np.mean(sh)),float(np.std(sh))],
               ratio_median=float(np.median(ratio)),skill=float(skill),cond_means=cm.tolist()),open('experiments/twinsteps.json','w'),indent=1)
np.save('/tmp/twin_r.npy',r); np.save('/tmp/twin_cm.npy',cm); np.save('/tmp/twin_bins.npy',bins)
