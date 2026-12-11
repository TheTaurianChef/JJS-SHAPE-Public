import numpy as np, math, scipy.linalg as la
from helix import build_tau, Z
N=510510; nuc=[d for d in range(1,N+1) if N%d==0]; w=0.05
for tau in [100,500,1000]:
    D,L,Q,G,U,ph=build_tau(nuc,w,tau)
    gv,gV=la.eigh(G); k=gv>1e-9*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.conj().T@Q@S); c=S@V[:,0]
    g=np.linspace(-tau-40,-tau+40,32000)
    F=np.array([np.trapezoid(ph*np.exp(1j*(x+tau)*U),U) for x in g])*(np.exp(1j*np.outer(g+tau,L))@c)
    A=np.abs(F); rms=np.sqrt(np.mean(A**2))
    mins=[i for i in range(1,len(g)-1) if A[i]<=A[i-1] and A[i]<=A[i+1] and A[i]<0.01*rms]; zs=-g[mins]
    zt=Z[(Z>tau-40)&(Z<tau+40)]
    near=[np.min(np.abs(zs-z)) for z in zt] if len(zs) else [9]*len(zt)
    extra=sum(np.min(np.abs(Z-z))>0.3 for z in zs)
    hit=sum(d<=0.01 for d in near)
    core=zt[np.abs(zt-tau)<15]; hitc=sum(np.min(np.abs(zs-z))<=0.01 for z in core) if len(zs) else 0
    print(f'height {tau}: lowest {ev[0]:+.2e} | zeta zeros within 40: {len(zt)}, found within 0.01: {hit} | within 15 of the center: {hitc}/{len(core)} | false dips {extra}',flush=True)
