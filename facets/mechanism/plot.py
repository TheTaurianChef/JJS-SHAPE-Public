import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=np.load('P2e6.npy').astype(float); res=(P%30).astype(int); X=P[-1]; L=np.log(P)
cols=[1,7,11,13,17,19,23,29]
def k7(r):
    for l,lane in enumerate((1,29)):
        x=lane
        for k in range(4):
            if x==r: return k,l
            x=x*7%30
Z=json.load(open('hear.json')); T=np.arange(1.0,40.0,0.02)
fig,ax=plt.subplots(6,1,figsize=(10,11),sharex=True); fig.patch.set_facecolor('#0d1016')
names={'00':'chi(7)=1, chi(29)=+1  (zeta)','01':'chi(7)=1, chi(29)=-1','10':'chi(7)=i, chi(29)=+1','11':'chi(7)=i, chi(29)=-1','20':'chi(7)=-1, chi(29)=+1','21':'chi(7)=-1, chi(29)=-1'}
for ax_,(key,nm) in zip(ax,names.items()):
    a,b=int(key[0]),int(key[1]); v=np.zeros(30,complex)
    for r in cols: k,l=k7(r); v[r]=(1j)**(a*k)*(-1)**(b*l)
    w=v[res]*L*P**-0.5*(1-P/X); S=np.zeros(len(T))
    for i in range(0,len(T),100):
        tb=T[i:i+100]; z=np.exp(-1j*np.outer(tb,L))@w
        if key=='00': z=z-X**(0.5-1j*tb)*(1/(0.5-1j*tb)-1/(1.5-1j*tb))
        S[i:i+100]=np.abs(z)
    ax_.set_facecolor('#0d1016'); ax_.plot(T,S,color='#c9a43b',lw=1)
    for zz in Z[key]['zeros']: ax_.axvline(zz,color='#4fa3e0',lw=0.8,alpha=0.7)
    ax_.set_title(nm+f"   heard {Z[key]['hit']}/{len(Z[key]['zeros'])} zeros",color='#e8e6df',fontsize=10,loc='left')
    ax_.tick_params(colors='#9aa0ad'); ax_.set_yticks([])
    for sp in ax_.spines.values(): sp.set_color('#39425a')
ax[-1].set_xlabel('height t on the critical line',color='#9aa0ad')
fig.suptitle("Primes to 2 million, sorted by the wheel's 8 columns and weighted by each 'note' (gold); true zeros of each L-function (blue)",color='#e8e6df',fontsize=10)
plt.tight_layout(); plt.savefig('hear.png',dpi=110,facecolor=fig.get_facecolor())
