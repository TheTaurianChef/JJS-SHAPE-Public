import numpy as np, math
X=4_000_000
s=np.ones(X+1,bool); s[:2]=False
for i in range(2,int(X**.5)+1):
    if s[i]: s[i*i::i]=False
lp=np.where(s,np.log(np.arange(X+1,dtype=float).clip(1)),0.0); theta=np.cumsum(lp)
lam=lp.copy()
for p in np.nonzero(s[:int(X**.5)+1])[0]:
    q=int(p)*int(p)
    while q<=X: lam[q]=math.log(p); q*=int(p)
psi=np.cumsum(lam)
print('Middle binomial C(2n,n): every prime in (n,2n] divides it once')
print('      n | primes in (n,2n]: sum log p | log C(2n,n) | excess | excess / n | sqrt(n)')
for n in [1000,10000,100000,1000000,2000000]:
    lc=math.lgamma(2*n+1)-2*math.lgamma(n+1); tg=theta[2*n]-theta[n]
    print(f'{n:>8} | {tg:12.1f} | {lc:12.1f} | {lc-tg:10.1f} | {(lc-tg)/n:.4f} | {math.sqrt(n):8.1f}')
# Chebyshev's 30-ratio: log of (x)!(x/30)!/((x/2)!(x/3)!(x/5)!) bounds psi within constant factors
T=lambda x: math.lgamma(math.floor(x)+1)
print("\nChebyshev's ratio x! (x/30)! / ((x/2)! (x/3)! (x/5)!) : psi(x) - its exact main term, compared with sqrt(x)")
for x in [10**4,10**5,10**6,4*10**6]:
    A=0.9212920229
    err=psi[x]-x
    print(f'x={x:>8}: psi(x)-x = {err:+9.1f} (|err|/sqrt x = {abs(err)/math.sqrt(x):.2f}) | Chebyshev bounds only guarantee |psi(x)-x| <= {0.1056*x:,.0f} (about 0.11 x)')
