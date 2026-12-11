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
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def term(x,rho): return -2*np.real(x**rho/rho)
def signal(u,plant=None):
    x=np.exp(u); S=(psi[np.minimum(x.astype(np.int64),X)]-x)/np.sqrt(x)
    if plant:
        b,g=plant; S=S+(term(x,complex(b,g))/2+term(x,complex(1-b,g))/2-term(x,complex(0.5,g)))/np.sqrt(x)
    return S
def bh(n):
    k=np.arange(n)/(n-1); return 0.35875-0.48829*np.cos(2*np.pi*k)+0.14128*np.cos(4*np.pi*k)-0.01168*np.cos(6*np.pi*k)
W=6.0; per=3000; freqs=np.arange(10,60,0.02); Us=np.arange(6,math.log(X)-0.01-W,0.25)
def scan(plant):
    C=[]
    for U in Us:
        u=np.linspace(U,U+W,int(W*per)); S=signal(u,plant); w=np.hanning(len(u))
        E=np.exp(-1j*np.outer(freqs,u)); C.append(np.abs(E@(S*w))/np.sum(w)*2)
    C=np.array(C)                                  # windows x heights
    t=Us+W/2; tc=t-t.mean()
    L=np.log(C); slope=(tc@(L-L.mean(0)))/(tc@tc)
    resid=L-L.mean(0)-np.outer(tc,slope); se=np.sqrt((resid**2).sum(0)/(len(t)-2)/(tc@tc))
    z=slope/se; strong=C.mean(0)>0.2*C.mean(0).max()*0.05   # ignore heights with almost no signal
    return z*strong, C.mean(0)
for label,plant in [('real primes',None),('zero #5 (32.94) moved to 0.52',(0.52,Z[4])),('zero #9 (48.01) moved to 0.51',(0.51,Z[8]))]:
    z,m=scan(plant)
    top=np.argsort(z)[::-1]
    peaks=[];
    for i in top:
        if all(abs(freqs[i]-freqs[j])>0.5 for j in peaks): peaks.append(i)
        if len(peaks)==3: break
    print(f'{label:<32}: strongest growth signals at heights '+', '.join(f'{freqs[i]:.2f} (score {z[i]:.1f})' for i in peaks),flush=True)
