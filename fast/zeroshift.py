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
P=[2,3,5,7,11,13,17]; N=math.prod(P); D=[1]
for p in P: D=D+[d*p for d in D]
theta=14.13
# copy at d + (psi(d) - d) = psi(d): the shift is the prime count's own error (the zeros' waves)
rel=lambda n: math.log(psi[n]/n)           # log(1 + s(n)/n)
tw=[(d, theta*(rel(d*p)-rel(d))) for d in D for p in P if d%p and d>=10]
print('average loop twist with the prime-count-error shift, by corner size:')
for lo,hi in [(10,1000),(1000,10**5),(10**5,10**7)]:
    f=[abs(t) for d,t in tw if lo<=d<hi]
    sg=[t for d,t in tw if lo<=d<hi]
    print(f'  {lo:g}-{hi:g}: {np.mean(f):.4f}  (signs: {sum(x>0 for x in sg)} up, {sum(x<0 for x in sg)} down)')
# decay rate: |psi(n)-n|/n against n over all n -> slope tells the largest real part of the zeros
ns=np.unique(np.logspace(3,7,400).astype(int)); rr=np.abs(psi[ns]-ns)/ns
# use a running maximum envelope over windows
env=[];xs=[]
for a in range(0,len(ns)-40,20): env.append(rr[a:a+40].max()); xs.append(ns[a+20])
sl=np.polyfit(np.log(xs),np.log(env),1)[0]
print(f'size of the relative wobble |psi(n)-n|/n falls like n^{sl:.2f}; RH predicts n^(-1/2) (a zero at real part b would give n^(b-1))')
print('for comparison, the sqrt(d) shift faded like d^(-1/2) as well')
