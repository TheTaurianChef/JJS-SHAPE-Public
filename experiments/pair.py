import mpmath as mp, numpy as np, math, json
mp.mp.dps=15
K=1500
Z=np.array([float(mp.zetazero(k).imag) for k in range(1,K+1)])
np.save('zeros1500.npy',Z)
U=Z/(2*math.pi)*np.log(Z/(2*math.pi*math.e))
d=[]
for i in range(K):
    diff=U[i+1:]-U[i]; d.extend(diff[diff<3.0])
d=np.array(d); bw=0.1; edges=np.arange(0,3.0001,bw)
h,_=np.histogram(d,edges); dens=h/(K*bw)
mid=edges[:-1]+bw/2
mont=1-(np.sin(np.pi*mid)/(np.pi*mid))**2
rows=[dict(u=round(float(m),2),zeros=round(float(x),3),montgomery=round(float(y),3)) for m,x,y in zip(mid,dens,mont)]
json.dump(rows,open('pair.json','w'))
for r in rows: print(r)
print('mean abs dev',np.abs(dens-mont).mean(),'pairs',len(d))
