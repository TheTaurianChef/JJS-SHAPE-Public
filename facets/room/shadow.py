# The shadow of the prime staircase to 1,000, layer by layer (Jason Viera Sr. & Claude, 24 Dec 2026)
import numpy as np, mpmath as mp, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sympy import primepi
X=np.arange(2,1001); pi=np.array([int(primepi(int(x))) for x in X])
li=lambda x: float(mp.li(x))
L1=np.array([li(x) for x in X]); L2=L1-np.array([li(x**.5) for x in X])/2
L3=L2-np.array([li(x**(1/3)) for x in X])/3
R=np.array([float(mp.riemannr(x)) for x in X])
for name,s in (('li(x)',L1),('li - squares',L2),('li - squares - cubes',L3),('Riemann R(x), all layers',R)):
    e=pi-s; print(f'{name:26s}: average miss {np.mean(np.abs(e)):.2f}, worst {np.max(np.abs(e)):.2f}')
fig,ax=plt.subplots(1,2,figsize=(12,4.8),facecolor='#0f1220')
for a in ax: a.set_facecolor('#0f1220'); a.tick_params(colors='#aab'); [s.set_color('#445') for s in a.spines.values()]
ax[0].step(X,pi,color='#ffb347',lw=1,where='post',label='primes (the staircase)'); ax[0].plot(X,L1,color='#6fd3ff',lw=1,label='li(x)'); ax[0].plot(X,R,color='#ffffff',lw=1,label='R(x)')
ax[0].legend(facecolor='#0f1220',labelcolor='w'); ax[0].set_title('The staircase to 1,000 and its shadows',color='w')
for s,c,l in ((L1,'#6fd3ff','li(x)'),(L2,'#9fe6a0','minus the squares'),(L3,'#ff8fb1','minus the cubes too'),(R,'#ffffff','all layers (Riemann R)')):
    ax[1].plot(X,pi-s,color=c,lw=.9,label=l)
for c in (8,27,125,343): ax[1].axvline(c,color='#ffb34755',lw=.8); ax[1].text(c,-9.5,f'{c}',color='#ffb347',fontsize=8,ha='center')
ax[1].axhline(0,color='#ffffff44'); ax[1].legend(facecolor='#0f1220',labelcolor='w',fontsize=8,loc='lower right'); ax[1].set_title('The miss: primes minus each shadow (cubes marked)',color='w'); ax[1].set_ylim(-10,3)
plt.tight_layout(); plt.savefig('visuals/shadow.png',dpi=120,facecolor='#0f1220')
