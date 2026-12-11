import numpy as np, math
X=10**8
s=np.ones(X+1,bool); s[:2]=False
for i in range(2,int(X**.5)+1):
    if s[i]: s[i*i::i]=False
ps=np.nonzero(s)[0]
lam=np.zeros(X+1)
for p in ps:
    lp=math.log(p); q=int(p)
    while q<=X: lam[q]=lp; q*=p
psi=np.cumsum(lam)
x=np.arange(X+1,dtype=float)
r=(psi[2:]-x[2:])/np.sqrt(x[2:])
i=np.argmax(np.abs(r))
print(f'max |log lcm(1..x) - x| / sqrt(x) for x<=1e8: {abs(r[i]):.3f} at x={i+2}')
xs=x[74:]; sch=np.sqrt(xs)*np.log(xs)**2/(8*math.pi)
print('Schoenfeld RH bound |psi-x| < sqrt(x) log^2 x/(8 pi) for 74<=x<=1e8 holds everywhere:',bool(np.all(np.abs(psi[74:]-xs)<sch)),
      f'; closest approach {np.max(np.abs(psi[74:]-xs)/sch):.3f} of the bound')
for N in [30,210,2310,30030,510510,9699690]:
    lf=math.lgamma(N+1); pf=N*math.log(N)-N
    print(f'N={N:>8}: log lcm(1..N) - N = {psi[N]-N:+9.2f}  (sqrt N = {math.sqrt(N):8.1f}, ratio {(psi[N]-N)/math.sqrt(N):+.3f}) | log N! leftover from N log N - N: {lf-pf:+.1f}')
