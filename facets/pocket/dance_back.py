"""The prime dance backwards (Jason): walk the first 100 primes' gaps from 541 down to 2."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('experiments/dance.py').read().split('ang=')[0])
def walk(gg):
    a=np.cumsum(np.radians(gg*30.0)); return np.r_[0,np.cumsum(np.cos(a))],np.r_[0,np.cumsum(np.sin(a))]
gb=g[::-1]; xf,yf=walk(g); xb,yb=walk(gb)
print('backward gaps (from 541):',gb[:16].tolist(),'...')
print('forward end distance %.2f, backward end distance %.2f'%(np.hypot(xf[-1],yf[-1]),np.hypot(xb[-1],yb[-1])))
print('total turning: %d degrees = %.2f full turns (same both ways)'%(int(g.sum()*30),g.sum()*30/360))
# is the backward path the forward path mirrored? compare shapes after rotation
fig,ax=plt.subplots(1,2,figsize=(11,5.6))
for A,(x,y,t,c) in zip(ax,[(xf,yf,'forwards: 2 -> 541','#c33'),(xb,yb,'backwards: 541 -> 2','#36c')]):
    A.plot(x,y,'-',color=c,lw=2); A.plot(x[0],y[0],'ko'); A.plot(x[-1],y[-1],'k*',ms=13)
    A.set_aspect('equal'); A.set_xticks([]); A.set_yticks([]); A.set_title(t+f'  (ends {np.hypot(x[-1],y[-1]):.2f} steps from start)',fontsize=10)
plt.suptitle('The first 100 primes danced both ways',fontsize=11); plt.tight_layout(); plt.savefig('/tmp/dance_back.png',dpi=110)
