import numpy as np, math, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
g=np.load('zeta_zeros_20000.npy'); d=np.diff(g); m=(g[1:]+g[:-1])/2; s=d*np.log(m/(2*np.pi))/(2*np.pi)
fig,ax=plt.subplots(1,2,figsize=(12,4.6)); fig.patch.set_facecolor('#0d1016')
for a in ax:
    a.set_facecolor('#0d1016'); a.tick_params(colors='#9aa0ad')
    for sp in a.spines.values(): sp.set_color('#39425a')
x=np.linspace(0,3,300)
ax[0].hist(s,bins=90,range=(0,3),density=True,color='#c9a43b',alpha=0.85,label='zeta: 22,478 zeros to height 20,000')
ax[0].plot(x,(32/math.pi**2)*x*x*np.exp(-4*x*x/math.pi),color='#4fa3e0',lw=2,label='random-matrix repulsion (GUE)')
ax[0].plot(x,np.exp(-x),color='#e0553f',lw=2,ls='--',label='no repulsion (Poisson)')
ax[0].set_title('Gaps between neighbouring zeros: almost never close',color='#e8e6df',fontsize=11)
ax[0].set_xlabel('gap (1 = average)',color='#9aa0ad'); ax[0].legend(facecolor='#1d2330',labelcolor='#e8e6df',fontsize=9)
ev=json.load(open('blend_events.json')); A=[1.0]+[e[0] for e in ev]; N=[0]+[e[1] for e in ev]
ax[1].step(A,N,where='post',color='#c9a43b',lw=2)
ax[1].set_xlim(1.0,0.5); ax[1].set_xlabel('blend: share of the pure note (1 = pure, has Euler product)',color='#9aa0ad')
ax[1].set_ylabel('zeros pushed off the line (to height 300)',color='#9aa0ad')
ax[1].set_title('Dilute the pure note: zeros collide and leave',color='#e8e6df',fontsize=11)
ax[1].annotate('first collision at 93.75% pure\n(height ~241)',(0.9375,2),(0.86,6.5),color='#e8e6df',arrowprops=dict(color='#9aa0ad',arrowstyle='->'))
plt.tight_layout(); plt.savefig('collision.png',dpi=110,facecolor=fig.get_facecolor())
