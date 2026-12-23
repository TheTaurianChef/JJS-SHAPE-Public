# A bump is attacked only if the mirror opposes it at EVERY point of the bump (one agreeing point saves it).
import numpy as np, json
L=np.load('line.npy'); T,A,B=L[:,0],L[:,1],L[:,2]
def zi(f): return np.nonzero(np.sign(f[:-1])*np.sign(f[1:])<0)[0]
ia,ib=zi(A),zi(B); za,zb=T[ia],T[ib]
d=json.load(open('bumps.json'))['bumps']; ac=np.array([b['a_c'] for b in d])
inside=[];opp=[]
for k in range(len(ia)-1):
    j0,j1=ia[k]+1,ia[k+1]+1; n=np.sum((ib>=j0)&(ib<j1-1)); inside.append(n)
    s=np.sign(A[(j0+j1)//2]); opp.append(np.all(s*B[j0:j1]<0))
inside=np.array(inside);opp=np.array(opp)
print(f'A zeros {len(za)}, B zeros {len(zb)}')
print('B zeros inside an A bump: 0 -> %d bumps, 1 -> %d, 2+ -> %d'%((inside==0).sum(),(inside==1).sum(),(inside>=2).sum()))
m=inside==0; print(f'bumps with no mirror zero inside: mirror on the same side {np.sum(m&~opp)}, opposite (attacked) {np.sum(m&opp)}')
print('check: attacked by a_c>0 = %d, by "opposite everywhere" = %d'%((ac>0).sum(),opp.sum()))
# where are the mirror zeros relative to A's zeros? offset in units of the local gap
off=[]
for z in za[1:-1]:
    k=np.searchsorted(za,z); gap=(za[k+1]-za[k-1])/2; j=np.argmin(abs(zb-z)); off.append((zb[j]-z)/gap)
off=np.array(off); print('nearest mirror zero, in gaps: median |offset| %.3f; share within 0.25 gap %.3f; within 0.1 %.3f'%(np.median(abs(off)),np.mean(abs(off)<0.25),np.mean(abs(off)<0.1)))
# random comparison: shift B's zeros by a random amount
rng=np.random.default_rng(1); sh=zb+rng.uniform(-50,50); sh=np.sort(sh)
offr=[(sh[np.argmin(abs(sh-z))]-z)/((za[np.searchsorted(za,z)+1]-za[np.searchsorted(za,z)-1])/2) for z in za[1:-1]]
print('same with mirror zeros slid at random: median |offset| %.3f, within 0.25 gap %.3f'%(np.median(np.abs(offr)),np.mean(np.abs(offr)<0.25)))
# the two waves cross zero alternately like interlacing? share of A bumps with exactly one B zero
print('share of bumps holding exactly one mirror zero: %.3f'%np.mean(inside==1))
