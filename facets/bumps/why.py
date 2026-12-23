# Why the mirror note pulls against so few bumps (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, mpmath as mp, json
L=np.load('line.npy'); T,A,B=L[:,0],L[:,1],L[:,2]
chi=[0,1,1j,-1j,-1]; chib=[0,1,-1j,1j,-1]; mp.mp.dps=15
def Lam(s,c): return (5/mp.pi)**((s+1)/2)*mp.gamma((s+1)/2)*mp.dirichlet(s,c)
s0=mp.mpc(0.3,2.1); phi=float(mp.arg(Lam(s0,chi)/Lam(1-s0,chib))/2)
g=np.array([0.5*t*np.log(5/np.pi)+mp.fp.loggamma(complex(1.5,t)/2).imag for t in T])
print(f'phi = {phi:.4f} rad ({np.degrees(phi):.1f} deg); offset between the two waves 2phi = {np.degrees(2*phi)%180:.1f} deg')
same=np.mean(np.sign(A)==np.sign(B)); d=(2*phi)%np.pi; d=min(d,np.pi-d)
print(f'line where A and B share sign: {same:.3f}; in-step prediction (cos(g-phi) vs cos(g+phi)): {1-d/np.pi:.3f}')
# in-step waves
A0=np.cos(g-phi); B0=np.cos(g+phi)
print('corr A vs cos(g-phi): %.3f ; B vs cos(g+phi): %.3f ; A vs B: %.3f'%(np.corrcoef(A,A0)[0,1],np.corrcoef(B,B0)[0,1],np.corrcoef(A,B)[0,1]))
d=json.load(open('bumps.json')); bumps=d['bumps']
res=[]
for b in bumps:
    k=np.argmin(abs(T-b['t']))
    # find A's peak in the bump interval: nearest local extremum
    lo,hi=max(k-60,1),min(k+60,len(T)-2); seg=np.abs(A[lo:hi]); j=lo+np.argmax(seg)
    off=np.angle(np.exp(1j*((g[j]-phi)-np.pi*np.round((g[j]-phi)/np.pi))))   # how far A's peak is from a crest of cos(g-phi)
    s=complex(0.5,T[j]); La=abs(mp.fp.dirichlet(s,chi)); Lb=abs(mp.fp.dirichlet(s,chib))
    res.append((b['a_c']>0,abs(off),La,Lb,b['a_c'],b['gap']))
r=np.array(res,dtype=float); att=r[:,0]>0
print(f'bumps attacked by the mirror: {att.sum()} of {len(r)} ({att.mean():.3f})')
print('peak offset from the in-step crest (deg): attacked median %.1f, others %.1f'%(np.degrees(np.median(r[att,1])),np.degrees(np.median(r[~att,1]))))
print('|L(chi)| at peak: attacked median %.2f, others %.2f; |L(chibar)|: attacked %.2f, others %.2f'%(np.median(r[att,2]),np.median(r[~att,2]),np.median(r[att,3]),np.median(r[~att,3])))
for cut in (15,30,45,60):
    m=np.degrees(r[:,1])>cut; print(f'  offset > {cut} deg: {m.sum()} bumps, share attacked {att[m].mean() if m.sum() else 0:.3f}; offset <= {cut}: share attacked {att[~m].mean():.4f}')
# Gram's law: count bumps where the pure wave is in step (each crest of cos(g-phi) holds exactly one bump)
json.dump(dict(phi=phi,same=float(same),rows=r.tolist()),open('why.json','w'))
