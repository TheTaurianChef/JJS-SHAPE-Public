"""Jason: the prime gaps as a dance, not a stairway. Walk the first 100 primes: each gap turns the dancer by gap x 30 degrees
(2 = 60, 4 = 120, 6 = 180: a step back, 12 = full turn: straight on), one step per prime. Also count the gap 'phrases' in threes."""
import numpy as np, json, collections, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return np.nonzero(s)[0]
P=primes(2000)[:100]; g=np.diff(P)
ang=np.cumsum(np.radians(g*30.0)); x=np.r_[0,np.cumsum(np.cos(ang))]; y=np.r_[0,np.cumsum(np.sin(ang))]
fig,ax=plt.subplots(figsize=(7,7))
ax.plot(x,y,'-',color='#888',lw=1)
cols={2:'#c33',4:'#36c',6:'#e3b341',8:'#2a9d8f',10:'#8e44ad',12:'#333',14:'#e07a5f',18:'#555'}
for i in range(len(g)):
    ax.plot([x[i],x[i+1]],[y[i],y[i+1]],'-',color=cols.get(int(g[i]),'#000'),lw=2.5)
for i,p in enumerate(P):
    if p in (2,3,5,7,11,13,29,31,41,43,97,101,307,541): ax.annotate(str(p),(x[i],y[i]),fontsize=8,xytext=(3,3),textcoords='offset points')
ax.plot(x[0],y[0],'ko'); ax.plot(x[-1],y[-1],'k*',ms=12)
for k,c in cols.items(): ax.plot([],[],color=c,lw=3,label=f'gap {k}')
ax.legend(fontsize=8,loc='best'); ax.set_aspect('equal'); ax.set_title('The first 100 primes as a dance: each gap turns the dancer (gap x 30 degrees)',fontsize=10)
ax.set_xticks([]); ax.set_yticks([]); plt.tight_layout(); plt.savefig('/tmp/dance.png',dpi=110)
tri=collections.Counter(tuple(int(v) for v in g[i:i+3]) for i in range(len(g)-2))
print('gaps of first 100 primes:',g.tolist())
print('end point after 99 steps: (%.2f, %.2f), distance %.2f from start'%(x[-1],y[-1],np.hypot(x[-1],y[-1])))
print('most common 3-gap phrases:',tri.most_common(6))
# do those phrases keep their place higher up? compare share among primes up to 1e7
Q=primes(10**7); G=np.diff(Q[25:]); big=collections.Counter(zip(G[:-2],G[1:-1],G[2:])); tot=sum(big.values())
for ph,c in tri.most_common(6): print(ph,'first 100:',round(c/(len(g)-2),3),' primes to 10^7:',round(big.get(tuple(np.array(ph)),0)/tot,4))
# random-gap dancer distance (same gap multiset, shuffled), to see if the real walk is unusually tight/loose
rng=np.random.default_rng(1); d=[]
for _ in range(2000):
    s=rng.permutation(g); a=np.cumsum(np.radians(s*30.0)); d.append(np.hypot(np.cos(a).sum(),np.sin(a).sum()))
print('shuffled dancers: distance mean %.2f, share ending closer than real: %.3f'%(np.mean(d),np.mean(np.array(d)<np.hypot(x[-1],y[-1]))))
