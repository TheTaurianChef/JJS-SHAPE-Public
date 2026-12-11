import mpmath as mp, numpy as np
mp.mp.dps=20
a=mp.mpf(2); k=2; w=mp.pi*k/a
f=lambda u: mp.sin(w*(u+a/2))
def F(t): return mp.quad(lambda u: f(u)*mp.e**(1j*t*u), [-a/2,a/2])
def Fa(t):
    # closed form
    t=mp.mpf(t)
    E=lambda x: a if abs(x)<1e-20 else (mp.e**(1j*x*a)-1)/(1j*x)
    return mp.e**(-1j*t*a/2)*(E(t+w)-E(t-w))/(2j)
h=lambda t: abs(Fa(t))**2
G=(1/mp.pi)*mp.quad(lambda t: h(t)*mp.re(mp.digamma(0.25+0.5j*t)), [0,5,20,100,1000,mp.inf])
am=mp.quad(lambda u: f(u)*mp.e**(-u/2),[-a/2,a/2]); ap=mp.quad(lambda u: f(u)*mp.e**(u/2),[-a/2,a/2])
P=2*am*ap
c0=mp.quad(lambda u: f(u)**2,[-a/2,a/2])
def c(s): return mp.quad(lambda v: f(v)*f(v+s),[-a/2,a/2-s])
R=-2*sum(mp.log(p)/mp.sqrt(n)*c(mp.log(n)) for n,p in [(2,2),(3,3),(4,2),(5,5),(7,7)])
Q=P-mp.log(mp.pi)*c0+G+R
Z=np.load('zeros.npy')
Qz=2*sum(h(g) for g in Z)
print('P',P,'G',G,'R',R,'c0',c0); print('Q',Q,'Qz',Qz)
