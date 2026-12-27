import numpy as np, json
src=open('experiments/chowlarings.py').read().split("prod=")[0]; exec(src)
res={}
for Nn in (10**5,10**6,10**7):
    l=lam[1:Nn+1].astype(np.int8); out={}
    for step in (1,2):
        sw=(l[:-step]!=l[step:]); rate=float(sw.mean())
        # chains along this step: walk each residue class mod step
        lens=[]
        for r in range(step):
            s=sw[r::step]; b=np.flatnonzero(np.diff(np.r_[0,s.astype(np.int8),0]))
            runs=(b[1::2]-b[::2])+1   # chain length = switches in a row + 1
            singles=np.sum(~s)-len(runs)+1
            lens.append((runs.sum()+max(singles,0), len(runs)+max(singles,0)))
        tot=sum(a for a,_ in lens); cnt=sum(b for _,b in lens)
        out[f'step {step}']=dict(switch_rate=rate,mean_chain=float(tot/cnt),longest=int(max(((np.diff(np.flatnonzero(np.diff(np.r_[0,sw[r::step].astype(np.int8),0])))[::2]).max()+1) for r in range(step))))
    res[Nn]=out; print(Nn,out,flush=True)
json.dump({str(k):v for k,v in res.items()},open('experiments/chains.json','w'),indent=1)
