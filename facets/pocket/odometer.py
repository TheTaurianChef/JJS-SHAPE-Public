import numpy as np, json
N=2*10**7
s=np.ones(N+1,bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
pr=np.flatnonzero(s); L=np.zeros(N+1); L[pr]=np.log(pr)
for p in pr[pr<=int(N**.5)]:
    pk=p*p
    while pk<=N: L[pk]+=np.log(p); pk*=p
psi=np.cumsum(L)
D=46656; B=pr[::D]; B=B[B<=N]
Z=np.sort(np.load('facets/halo/zeta_zeros_20000.npy'))
def bridge(x,kind):
    x=float(x); g=Z
    if kind=='d': rho=0.75+1j*g
    else: rho=0.5+1j*g
    lx=np.log(x)
    if kind in('a','d'): t=np.exp(rho*lx)/rho
    if kind=='b': t=np.exp(rho*lx)
    if kind=='c': t=np.exp(rho*lx)/rho**2
    return -2*np.real(t.sum())
e=np.array([(psi[B[k+1]-1]+L[B[k+1]]*0.5-psi[B[k]-1]-L[B[k]]*0.5)-(B[k+1]-B[k]) for k in range(len(B)-1)])
room=e/np.sqrt(B[1:])
res=dict(shells=len(e),room_max=float(np.abs(room).max()),room_mean=float(np.abs(room).mean()),carry_last=float(psi[B[-1]]),boundary_last=int(B[-1]))
print('shells',len(e),'room |e|/sqrt N: max %.3f mean %.3f'%(res['room_max'],res['room_mean']))
for k in 'abcd':
    r=np.array([bridge(B[i+1],k)-bridge(B[i],k) for i in range(len(e))])
    c=float(np.corrcoef(r,e)[0,1]); ratio=float(np.std(r)/np.std(e))
    res[k]=dict(corr=c,size_ratio=ratio); print(k,'corr %.3f  size ratio %.3g'%(c,ratio),flush=True)
json.dump(res,open('experiments/odometer.json','w'),indent=1)
np.save('experiments/odometer_e.npy',np.c_[B[1:],e,[bridge(B[i+1],'a')-bridge(B[i],'a') for i in range(len(e))]])
