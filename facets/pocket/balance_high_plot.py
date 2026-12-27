"""Chart for the higher-up balance split (windows 13, 29, 53, 97). Jason Viera Sr. & Claude, 27 Dec 2026."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W=(13,29,53,97); D={l:json.load(open(f'experiments/balance_{l}.json')) for l in W}; E=json.load(open('experiments/balance_high_eval.json'))
isp=lambda n: n>1 and all(n%q for q in range(2,int(n**.5)+1))
fig=plt.figure(figsize=(12,8.6)); cols={13:'#36c',29:'#2a9d8f',53:'#e3b341',97:'#c33'}
ax=fig.add_subplot(2,2,1)
ax.plot(W,[D[l]['shares']['2'] for l in W],'o-',color='#c33',label="prime 2's share")
ax2=ax.twinx(); ax2.plot(W,[D[l]['shares']['3'] for l in W],'s--',color='#36c',label="prime 3's share")
ax.set_xlabel('window (primes up to)'); ax.set_ylabel("prime 2's share",color='#c33'); ax2.set_ylabel("prime 3's share",color='#36c')
ax.set_ylim(.97,1.0); ax2.set_ylim(0,.03); ax.set_title("Prime 2 keeps ~98-99% at every window\n(slowly easing toward 0.98, prime 3 picking up the rest)",fontsize=10)
ax=fig.add_subplot(2,2,2)
for l in W:
    ns=sorted(int(n) for n in D[l]['shares'] if 0<D[l]['shares'][n] and int(n)<=l/2)
    ax.plot(ns,[np.log10(D[l]['shares'][str(n)]) for n in ns],'o-',ms=3,color=cols[l],label=f'window {l}')
ax.set_xlabel('prime power n'); ax.set_ylabel('share (log10)'); ax.set_xlim(1,50); ax.set_ylim(-100,2); ax.legend(fontsize=8)
ax.set_title('One falling curve by size at every window (no order breaks),\nflattening as the window widens',fontsize=10)
ax=fig.add_subplot(2,2,3); d=D[97]; cc=['2','3','4','5','7','8','9','11']
H=np.array([[max(d['higher'][str(r)]['shares'].get(c,0),1e-8) for c in cc] for r in range(5)])
im=ax.imshow(np.log10(H),cmap='magma',vmin=-4,vmax=0,aspect='auto'); ax.set_xticks(range(len(cc))); ax.set_xticklabels(cc)
ax.set_yticks(range(5)); ax.set_yticklabels([f'#{r}' for r in range(5)]); ax.set_xlabel('prime power (window 97)')
ax.set_title('Staircase at window 97: same order 3, 4, 5, 7 as before,\nbut 3 and 5 already pass 1% a step early (rule failed)',fontsize=10)
plt.colorbar(im,ax=ax,fraction=.04,label='log10 share')
ax=fig.add_subplot(2,2,4); P=(2,3,5,7); x=np.arange(len(W))
for i,p in enumerate(P):
    own=[E[str(l)]['P4'][str(p)]['own'] for l in W]; oth=[max(E[str(l)]['P4'][str(p)]['others']) for l in W]
    ax.plot(x+i*0.05,own,'o-',label=f'prime {p}: own comb'); 
ax.axhline(1.5,color='k',ls=':',lw=1); ax.set_xticks(x); ax.set_xticklabels([str(l) for l in W]); ax.set_xlabel('window')
ax.set_ylabel('band-ownership score (1 = no preference)'); ax.legend(fontsize=8)
ax.set_title('Do primes own bands near 2 pi k / log p? Not yet:\nonly 3 (and 5 at 97) cross the 1.5 bar',fontsize=10)
plt.tight_layout(); plt.savefig('/home/claude/jjs-shape-public/docs/cubewheels/balance_high.png',dpi=105)
