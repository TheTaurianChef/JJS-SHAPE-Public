import numpy as np, json
N=2*9699690+10
s=np.ones(N+1,bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
L=np.zeros(N+1); pr=np.flatnonzero(s); L[pr]=np.log(pr)
for p in pr[pr<=int(N**.5)]:
    pk=p*p
    while pk<=N: L[pk]+=np.log(p); pk*=p
C=np.cumsum(L/np.maximum(np.arange(N+1),1))
Z=np.sort(np.load('facets/halo/zeta_zeros_20000.npy'))
P=[6,30,210,2310,30030,510510,9699690]
def zterm(x,beta,g):  # contribution of the pair beta +- i g to sum_{x<n<=2x} Lambda(n)/n
    r=beta+1j*g-1; return -2*np.real(((2*x)**r-x**r)/r)
res={}
for x in P:
    real=C[2*x]-C[x]-np.log(2)
    zr=float(np.sum(zterm(x,0.5,Z)))
    # trivial zeros + constant terms: sum over -2k of -( (2x)^(-2k-1) - x^(-2k-1) )/(-2k-1): tiny; include
    triv=sum(((2*x)**(-2*k-1)-x**(-2*k-1))/(2*k+1) for k in range(1,50))
    row=dict(real=float(real),zeros=zr+triv,m_eps_real=float(np.sqrt(x)*abs(real)))
    for b in [0.6,0.75]:
        for g in [50,200]:
            row[f'm*extra b={b} g={g}']=float(np.sqrt(x)*abs(zterm(x,b,g)))
    res[x]=row
    print(x,' '.join(f'{k}={v:.4g}' for k,v in row.items()),flush=True)
json.dump({str(k):v for k,v in res.items()},open('experiments/onionzeros.json','w'),indent=1)
