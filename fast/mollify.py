import numpy as np, math
X=10**7
s=np.ones(X+1,bool); s[:2]=False
for i in range(2,int(X**.5)+1):
    if s[i]: s[i*i::i]=False
lam=np.where(s,np.log(np.arange(X+1,dtype=float).clip(1)),0.0)
for p in np.nonzero(s[:int(X**.5)+1])[0]:
    q=int(p)*int(p)
    while q<=X: lam[q]=math.log(p); q*=int(p)
psi=np.cumsum(lam)
g=14.134725
def term(x,rho): return -2*np.real(x**rho/rho)
def signal(u,b):
    x=np.exp(u); S=(psi[np.minimum(x.astype(np.int64),X)]-x)/np.sqrt(x)
    if b is None: return S
    return S+(term(x,complex(b,g))/2+term(x,complex(1-b,g))/2-term(x,complex(0.5,g)))/np.sqrt(x)
print('Filtered detector: strength of the wave at height 14.13 inside each window of log x (width 2), raw max in brackets')
for b in [None,0.6,0.55,0.52]:
    row=[]
    for lo in range(6,16,2):
        u=np.linspace(lo,lo+2,20000); S=signal(u,b)
        w=np.hanning(len(u)); c=abs(np.sum(S*w*np.exp(-1j*g*u))/np.sum(w))*2   # tuned filter = a simple mollifier at that frequency
        row.append(f'{c:.3f} ({np.abs(S).max():.2f})')
    print(f'  {"real primes" if b is None else f"zero moved to {b}":<18}: '+' | '.join(row))
print('windows: log x = 6-8, 8-10, 10-12, 12-14, 14-16 (x up to 8.9 million)')
