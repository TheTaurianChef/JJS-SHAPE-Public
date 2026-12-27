import numpy as np, json
src=open('experiments/fingerprint.py').read().split("res={}")[0]
exec(src)
fakes=[gue_fake(s) for s in range(3)]
bins=[(100,500),(500,1000),(1000,2000),(2000,3000),(3000,6000)]
Hs=[0,1000,2000,4000,7000,10000,14000,T+1]; res={}
print('H      '+'  '.join(f'{a}-{b}' for a,b in bins))
for Hc in Hs:
    row=[]
    for f in fakes:
        g=np.concatenate([Z[Z<=Hc],f[f>Hc]]); D=dens(g)
        row.append([score(D,a,b)[0] for a,b in bins])
    m=np.mean(row,0); res[int(Hc)]=m.tolist()
    print(f'{int(Hc):6d} '+'  '.join(f'{v:+.2f}' for v in m),flush=True)
json.dump(dict(bins=bins,res=res),open('experiments/swap.json','w'),indent=1)
