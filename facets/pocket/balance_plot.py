"""Chart for balance.py (Jason Viera Sr. & Claude, 27 Dec 2026)."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
D={l2:json.load(open(f'experiments/balance_{l2}.json')) for l2 in (13,29)}
def isprime(n): return n>1 and all(n%q for q in range(2,int(n**.5)+1))
fig=plt.figure(figsize=(12,8.6))
# 1: shares vs n
ax=fig.add_subplot(2,2,1)
for l2,c in ((13,'#36c'),(29,'#c33')):
    d=D[l2]; ns=sorted(int(n) for n in d['shares'] if d['shares'][n]>0 and int(n)<l2)
    y=[np.log10(d['shares'][str(n)]) for n in ns]
    ax.plot(ns,y,'-',color=c,alpha=.5); 
    ax.plot([n for n in ns if isprime(n)],[np.log10(d['shares'][str(n)]) for n in ns if isprime(n)],'o',color=c,label=f'window {l2}: primes')
    ax.plot([n for n in ns if not isprime(n)],[np.log10(d['shares'][str(n)]) for n in ns if not isprime(n)],'s',mfc='white',color=c,label=f'window {l2}: prime powers')
ax.set_xlabel('prime power n'); ax.set_ylabel('share of the cancellation (log10)'); ax.set_ylim(-95,5)
ax.set_title('Who cancels the background? Prime 2 does ~99%',fontsize=11); ax.legend(fontsize=8)
ax.annotate('2: 0.99',(2,0),xytext=(6,-8),fontsize=9,arrowprops=dict(arrowstyle='->'))
ax.annotate('3: 0.01',(3,-1.9),xytext=(8,-20),fontsize=9,arrowprops=dict(arrowstyle='->'))
# 2: pole vs arch vs primes, totals
ax=fig.add_subplot(2,2,2)
for i,l2 in enumerate((13,29)):
    d=D[l2]; prim=-sum(v*d['B'] for v in d['shares'].values())
    ax.bar(np.arange(3)+i*.38,[d['pole'],d['arch'],prim],width=.36,color=['#e3b341','#6a6','#c33'],alpha=.6+.4*i,label=f'window {l2}')
ax.set_xticks(np.arange(3)+.19); ax.set_xticklabels(['pole of zeta','gamma (archimedean)\npart','all prime powers'])
ax.axhline(0,color='k',lw=.8); ax.set_title('The pole and the gamma part nearly cancel;\nthe primes take the last ~5%',fontsize=11)
for i,l2 in enumerate((13,29)): ax.text(2+i*.38,-0.25,f"{-D[l2]['B']:.3f}",ha='center',fontsize=8)
ax.legend(fontsize=8)
# 3: band heat map, window 29
ax=fig.add_subplot(2,2,3); d=D[29]
rows=['background','2','3','4','5','7','8','9','11']; J=8
M=np.array([np.array(d['bands']['pole'][:J])+np.array(d['bands']['arch'][:J])]+[d['bands'][r][:J] for r in rows[1:]])
im=ax.imshow(M,cmap='RdBu_r',norm=SymLogNorm(1e-4,vmin=-1,vmax=1),aspect='auto')
ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); ax.set_xticks(range(J)); ax.set_xlabel('band j (frequency 1.87 j), window 29')
ax.set_title('Band by band: background lives in bands 0-2;\nsmall primes all work hard there, mostly cancelling each other',fontsize=10)
plt.colorbar(im,ax=ax,fraction=.04)
# 4: staircase of higher eigenvectors, window 29
ax=fig.add_subplot(2,2,4); cols=['2','3','4','5','7','8','9','11']
H=np.array([[max(d['higher'][str(r)]['shares'][c],1e-12) for c in cols] for r in range(5)])
im=ax.imshow(np.log10(H),cmap='magma',vmin=-6,vmax=0,aspect='auto')
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.set_yticks(range(5))
ax.set_yticklabels([f"#{r} ({d['higher'][str(r)]['eig']})" for r in range(5)],fontsize=8)
ax.set_xlabel('prime power'); ax.set_title('Next eigenvectors: each step up brings in the next prime',fontsize=10)
plt.colorbar(im,ax=ax,fraction=.04,label='log10 share')
plt.tight_layout(); plt.savefig('/home/claude/jjs-shape-public/docs/cubewheels/balance.png',dpi=105)
