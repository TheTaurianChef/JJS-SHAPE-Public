# Listening for the room: walls (smooth count) and echoes (primes) from the zeros (Jason Viera Sr. & Claude, 24 Dec 2026)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sympy import factorint
Z=np.load('facets/halo/zeta_zeros_20000.npy')
th=lambda t: t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)
T=np.linspace(15,Z[-1]-1,20000); N=np.searchsorted(Z,T); Ns=th(T)/np.pi+1; S=N-Ns
print(f'zeros: {len(Z)} up to {Z[-1]:.0f}. real count minus the room\'s smooth count: mean {S.mean():+.3f}, worst {np.abs(S).max():.2f}, typical {S.std():.3f}')
Zs=Z[Z<2500]; x=np.linspace(0.3,4.3,8001); w=np.cos(np.pi/2*Zs/2500)**2   # taper, zeros below 2,500
E=np.array([np.sum(w*np.cos(Zs*xx)) for xx in x])
pk=[(np.log(n),n) for n in range(2,74) if len(factorint(n))==1]
fig,ax=plt.subplots(2,1,figsize=(11,7.5),facecolor='#0f1220')
for a in ax: a.set_facecolor('#0f1220'); a.tick_params(colors='#aab'); [s.set_color('#445') for s in a.spines.values()]
m=T<400; ax[0].plot(T[m],S[m],color='#6fd3ff',lw=.9); ax[0].axhline(0,color='#ffffff55')
ax[0].set_title('The walls: real zero count minus the smooth count of the xp room (Berry-Keating): always within about 1',color='w'); ax[0].set_xlabel('height',color='#aab')
ax[1].plot(x,E,color='#ffb347',lw=.8)
for lx,n in pk:
    ax[1].axvline(lx,color='#ffffff22',lw=.6); ax[1].text(lx,E.min()*1.05,str(n),color='#ccd',fontsize=7,ha='center')
ax[1].set_title('The echoes: zeros summed as waves. Dips sit at log 2, log 3, log 4, log 5, log 7, log 8, log 9 ... the prime powers',color='w')
ax[1].set_xlabel('x (echo length)',color='#aab')
plt.tight_layout(); plt.savefig('visuals/room.png',dpi=120,facecolor='#0f1220')
# how well do the dips line up with prime powers?
from scipy.signal import find_peaks
i,_=find_peaks(-E,prominence=np.std(E)*1.5); dips=x[i]
lp=np.array([l for l,_ in pk])
match=[(round(float(d),3), min(lp,key=lambda l:abs(l-d))) for d in dips]
print('deep dips:',len(dips),' within 0.02 of log(prime power):',sum(abs(d-l)<0.02 for d,l in match))
print('first dips -> nearest prime power:',[(d,int(round(np.exp(l)))) for d,l in match[:12]])
