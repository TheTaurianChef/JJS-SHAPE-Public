# High-precision ground state of the ACLG window form (even block) and its transform zeros (Jason Viera Sr. & Claude, 23 Dec 2026)
import sys, math, time, json, numpy as np, mpmath as mp
from flint import arb, arb_mat, ctx
sys.path.insert(0,'..'); import zside
PREC=int(sys.argv[2]) if len(sys.argv)>2 else 220; ctx.prec=PREC; mp.mp.prec=PREC
l2=int(sys.argv[1])
N=int(2*l2+40); L=mp.log(l2)
# composite Gauss-Legendre nodes on [0, L] at high precision
DEG=24; PIECES=max(100,2*N)
xg,wg=zip(*[(mp.mpf(a),mp.mpf(b)) for a,b in zip(*[[mp.mpf(0)]*0,[mp.mpf(0)]*0])]) if False else (None,None)
import mpmath.calculus.quadrature as Q
gl=Q.GaussLegendre(mp.mp); nodes=gl.calc_nodes(6,PREC)     # degree 3*2^(5-1)=48 nodes on [-1,1]
t0=time.time()
Y=[];W=[]
h=L/PIECES
for k in range(PIECES):
    a=k*h
    for (x,w) in nodes:
        Y.append(a+h*(x+1)/2); W.append(w*h/2)
Ya=[arb(mp.nstr(y,PREC//3)) for y in Y]; Wa=[arb(mp.nstr(w,PREC//3)) for w in W]
La=arb(mp.nstr(L,PREC//3))
kk=[ y.exp().sqrt()/(y.exp()-(-y).exp()) for y in Ya]          # k(y) = e^{y/2}/(e^y - e^-y)
ch=[ 2*(y/2).cosh() for y in Ya]
rho=[c-k for c,k in zip(ch,kk)]
em=[ 2*(-y/2).exp() for y in Ya]
print(f'l^2={l2} N={N} nodes {len(Ya)} prec {PREC} bits; setup {time.time()-t0:.0f}s',flush=True)
# prime powers
P=[p for p in range(2,l2+1) if all(p%q for q in range(2,int(p**.5)+1))]
pts=[]
for p in P:
    m=1
    while p**m<=l2:
        pts.append((m*arb(p).log(), arb(p).log()*arb(p)**arb(-m/2))); m+=1
twopi=2*arb.pi()
theta=[twopi*y/La for y in Ya]
# recurrence for cos(n theta), sin(n theta)
c1=[t.cos() for t in theta]; s1=[t.sin() for t in theta]
cn=[arb(1)]*len(Ya); sn=[arb(0)]*len(Ya)
S=[arb(0)]*(N+1); D=[arb(0)]*(N+1)
logs=arb(4)*arb.pi(); WR0=logs.log()+arb(mp.nstr(mp.euler,PREC//3))-2*((-La).exp()).atanh()
for n in range(N+1):
    if n>0:
        cn,sn=[c*a-s*b for c,s,a,b in zip(cn,sn,c1,s1)],[s*a+c*b for c,s,a,b in zip(cn,sn,c1,s1)]
    # S_n = int rho sin - sum a sin(2 pi n yp/L)
    I=arb(0)
    for w,r,s in zip(Wa,rho,sn): I+=w*r*s
    S[n]=I-sum((a*(twopi*n*yp/La).sin() for yp,a in pts),arb(0))
    # diagonal
    t=[2*(1-y/La)*c for y,c in zip(Ya,cn)]
    I1=arb(0);I2=arb(0)
    for w,tt,c_,e_,k_ in zip(Wa,t,ch,em,kk): I1+=w*tt*c_; I2+=w*(tt-e_)*k_
    D[n]=I1-(WR0+I2)-sum((a*2*(1-yp/La)*(twopi*n*yp/La).cos() for yp,a in pts),arb(0))
    if n%20==0: print(f'  n={n} ({time.time()-t0:.0f}s)',flush=True)
def Qc(n,m):
    if n==m: return D[abs(n)]
    Sn=S[n] if n>=0 else -S[-n]; Sm=S[m] if m>=0 else -S[-m]
    return (Sn-Sm)/(arb.pi()*(m-n))
r2=arb(2).sqrt()
E=arb_mat(N+1,N+1)
for i in range(N+1):
    for j in range(N+1):
        if i==0 and j==0: E[i,j]=Qc(0,0)
        elif i==0: E[i,j]=(Qc(0,j)+Qc(0,-j))/r2
        elif j==0: E[i,j]=(Qc(i,0)+Qc(-i,0))/r2
        else: E[i,j]=(Qc(i,j)+Qc(i,-j)+Qc(-i,j)+Qc(-i,-j))/2
E=arb_mat([[E[i,j].mid() for j in range(N+1)] for i in range(N+1)])
print(f'matrix built ({time.time()-t0:.0f}s)',flush=True)
# inverse iteration then Rayleigh quotient
x=arb_mat([[arb(1)/(i+1)] for i in range(N+1)])
def norm(v): return sum((v[i,0]**2 for i in range(v.nrows())),arb(0)).sqrt()
for it in range(60):
    x=E.solve(x,nonstop=True,algorithm='approx'); x=arb_mat([[x[i,0].mid()] for i in range(N+1)]); nx=norm(x); x=x*(1/nx)
lam=(x.transpose()*E*x)[0,0]
def resid(v,l): return float(norm(E*v-v*l).mid())
best=resid(x,lam)
for it in range(8):
    try:
        y=(E-lam.mid()*arb_mat.eye(N+1)).solve(x,nonstop=True,algorithm='approx'); y=arb_mat([[y[i,0].mid()] for i in range(N+1)])
        y=y*(1/norm(y)); y=arb_mat([[y[i,0].mid()] for i in range(N+1)]); ly=(y.transpose()*E*y)[0,0]
        r=resid(y,ly)
    except Exception: break
    if not (r==r) or r>=best: break
    x,lam,best=y,ly,r
res=norm(E*x-x*lam)
print(f'ground eigenvalue {lam.mid().str(8, radius=False)}  residual {res.mid().str(3, radius=False)} ({time.time()-t0:.0f}s)',flush=True)
v=np.array([float(x[i,0].mid()) for i in range(N+1)]); Lf=float(L)
w=2*math.pi*np.arange(N+1)/Lf
def F(z):
    z=np.asarray(z,float)
    def Sx(om):
        d=z-om; small=np.abs(d)<1e-12; return np.where(small,Lf,2*np.sin(d*Lf/2)/np.where(small,1,d))
    tot=v[0]*Sx(0.0)
    for j in range(1,N+1): tot=tot+(-1)**j*v[j]/math.sqrt(2)*(Sx(w[j])+Sx(-w[j]))   # (-1)^j: basis centred on the window
    return tot
t=np.linspace(1,52,80000); f=F(t); s=np.nonzero(np.sign(f[:-1])!=np.sign(f[1:]))[0]
zz=t[s]-f[s]*(t[s+1]-t[s])/(f[s+1]-f[s])
# polish each zero by bisection in mpmath on the float vector is enough for ~1e-12
def polish(a):
    for _ in range(30):
        h=1e-7; fa=F(np.array([a]))[0]; d=(F(np.array([a+h]))[0]-F(np.array([a-h]))[0])/(2*h)
        if d==0: break
        na=a-fa/d
        if abs(na-a)<1e-15: a=na; break
        a=na
    return a
zz=np.array([polish(a) for a in zz])
Z=zside.Z[:10]; err=[float(np.min(np.abs(zz-z))) for z in Z]
print(f'l^2={l2}: errors to zeta zeros 1..10: '+' '.join(f'{e:.2e}' for e in err),flush=True)
json.dump(dict(l2=l2,N=N,prec=PREC,lam=lam.mid().str(30,radius=False),err=err,zeros=zz[:14].tolist()),open(f'hp_{l2}.json','w'),indent=1)

# ---- high-precision zero polishing (arb), against mpmath zeta zeros
vs=[x[i,0].mid() for i in range(N+1)]
open(f'hp_vec_{l2}.txt','w').write('\n'.join(a.str(PREC//4,radius=False) for a in vs))
def Fa(z):
    tot=vs[0]*Sa(z,arb(0))
    for j in range(1,N+1):
        wj=2*arb.pi()*j/La
        tot+=(-1)**j*vs[j]/r2*(Sa(z,wj)+Sa(z,-wj))
    return tot
def Sa(z,om):
    d=z-om
    return 2*(d*La/2).sin()/d
mp.mp.dps=max(30,PREC//4)
hz=[]
for k in range(10):
    g=mp.zetazero(k+1).imag
    a=arb(mp.nstr(mp.mpf(zz[np.argmin(np.abs(zz-float(g)))]),20))
    for it in range(60):
        h=arb(10)**(-(PREC//8))
        fa=Fa(a); d=(Fa(a+h)-Fa(a-h))/(2*h); na=(a-fa/d).mid()
        if abs(float((na-a).mid()))==0 or abs((na-a).mid())<arb(10)**(-(PREC//5)): a=na; break
        a=na
    e=abs(a-arb(mp.nstr(g,PREC//4)))
    hz.append(e.mid().str(3,radius=False))
print(f'l^2={l2}: HIGH-PRECISION errors to zeta zeros 1..10: '+' '.join(hz),flush=True)
J=json.load(open(f'hp_{l2}.json')); J['hp_err']=hz; json.dump(J,open(f'hp_{l2}.json','w'),indent=1)
