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
g=14.134725; umax=math.log(X)-0.01
def term(x,rho): return -2*np.real(x**rho/rho)
def signal(u,b):
    x=np.exp(u); S=(psi[np.minimum(x.astype(np.int64),X)]-x)/np.sqrt(x)
    if b is None: return S
    return S+(term(x,complex(b,g))/2+term(x,complex(1-b,g))/2-term(x,complex(0.5,g)))/np.sqrt(x)
def bh(n):  # Blackman-Harris 4-term: much lower leakage than Hann
    k=np.arange(n)/(n-1); return 0.35875-0.48829*np.cos(2*np.pi*k)+0.14128*np.cos(4*np.pi*k)-0.01168*np.cos(6*np.pi*k)
wins={'Hann, width 2':(np.hanning,2.0),'Blackman-Harris, width 2':(bh,2.0),'Blackman-Harris, width 4':(bh,4.0)}
print('estimated drift rate (real part of the zero minus 1/2) from the growth of the 14.13 wave, log x from 6 to 16:')
for name,(wf,W) in wins.items():
    row=[]
    for b in [None,0.52,0.51]:
        Us=np.arange(6,umax-W,0.25); c=[]
        for U in Us:
            u=np.linspace(U,U+W,int(W*20000)); S=signal(u,b); w=wf(len(u))
            c.append(abs(np.sum(S*w*np.exp(-1j*g*u))/np.sum(w))*2)
        c=np.array(c); slope=np.polyfit(Us+W/2,np.log(c),1)[0]
        resid=np.std(np.log(c)-np.polyval(np.polyfit(Us+W/2,np.log(c),1),Us+W/2))
        row.append(f'{"real primes" if b is None else "zero at "+str(b)}: {slope:+.4f} (wiggle {resid:.4f})')
    print(f'  {name:<26}: '+' | '.join(row),flush=True)
print('a zero at 0.52 should show +0.02, at 0.51 +0.01; real primes should show 0')
