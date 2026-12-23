# Bump rule for other pure notes (Jason Viera Sr. & Claude, 23 Dec 2026). Usage: bumps_q.py q H
import numpy as np, mpmath as mp, json, sys, time, cmath
q=int(sys.argv[1]); H=float(sys.argv[2])
g0={7:3,13:2}[q]; order={7:6,13:4}[q]
w=cmath.exp(2j*cmath.pi/order); chi=[0]*q; x=1
for k in range(q-1): chi[x]=w**k; x=x*g0%q
chib=[c.conjugate() for c in chi]
assert abs(chi[q-1]+1)<1e-12, 'want an odd character'
mp.mp.dps=15
def Lam(s,c): return (q/mp.pi)**((s+1)/2)*mp.gamma((s+1)/2)*mp.dirichlet(s,c)
s0=mp.mpc(0.3,2.1); phi=float(mp.arg(Lam(s0,chi)/Lam(1-s0,chib))/2)
# check the rotation makes both real on the line
s1=complex(0.5,7.3); gg=0.5*7.3*np.log(q/np.pi)+mp.fp.loggamma((s1+1)/2).imag
print('imag check', abs((np.exp(1j*(gg-phi))*mp.fp.dirichlet(s1,chi)).imag), abs((np.exp(1j*(gg+phi))*mp.fp.dirichlet(s1,chib)).imag))
T=np.arange(1.0,H,0.02); t0=time.time(); AB=[]
for t in T:
    s=complex(0.5,t); g=0.5*t*np.log(q/np.pi)+mp.fp.loggamma((s+1)/2).imag
    AB.append(((np.exp(1j*(g-phi))*mp.fp.dirichlet(s,chi)).real,(np.exp(1j*(g+phi))*mp.fp.dirichlet(s,chib)).real))
AB=np.array(AB); A,B=AB[:,0],AB[:,1]; print(f'{len(T)} pts {time.time()-t0:.0f}s',flush=True)
np.save(f'line_q{q}.npy',np.c_[T,A,B])
def zeros(f):
    i=np.nonzero(np.sign(f[:-1])*np.sign(f[1:])<0)[0]; return i,T[i]-f[i]*(T[i+1]-T[i])/(f[i+1]-f[i])
iz,z=zeros(A); izb,zb=zeros(B); bumps=[]
for k in range(len(iz)-1):
    j0,j1=iz[k]+1,iz[k+1]+1; a_,b_=A[j0:j1],B[j0:j1]; s=np.sign(a_[len(a_)//2])
    opp=np.maximum(0,-s*b_); ac=float((opp/(np.abs(a_)+opp)).min()); p=np.argmax(np.abs(a_))
    mid=(z[k]+z[k+1])/2; gap=(z[k+1]-z[k])*np.log(q*mid/(2*np.pi))/(2*np.pi)
    nb=int(np.sum((izb>=j0)&(izb<j1-1))); bumps.append((mid,gap,abs(a_[p]),ac,nb,float(s*b_[p])))
b=np.array(bumps); t_,gap,pk,ac,nb,mr=b.T
print(f'q={q}: {len(z)} zeros, {len(b)} bumps; phi={np.degrees(phi):.1f} deg')
for a in (0.95,0.9,0.8):
    print(f'  a={a}: predicted lost {2*int(np.sum(ac>a))}, actually lost {len(z)-len(zeros(a*A+(1-a)*B)[1])}')
c=np.polyfit(np.log(gap),np.log(pk),1); print(f'  peak ~ gap^{c[0]:.2f}, corr {np.corrcoef(np.log(gap),np.log(pk))[0,1]:.2f}')
m0=nb==0; print(f'  attackable {np.mean(ac>0):.3f}; mirror zero inside {np.mean(~m0):.3f}; no zero inside & same side {np.mean(mr[m0]>0):.3f}')
for lo,hi in [(0,250),(250,500),(500,750),(750,1000)]:
    m=(t_>=lo)&(t_<hi); print(f'  {lo}-{hi}: weakest a_c {ac[m].max():.4f}, broken at 0.9: {np.mean(ac[m]>0.9):.3f}')
q20=np.argsort(-ac)[:20]; print(f'  20 weakest: median gap {np.median(gap[q20]):.2f} vs all {np.median(gap):.2f}')
json.dump(dict(q=q,phi=phi,bumps=b.tolist()),open(f'bumps_q{q}.json','w'))
