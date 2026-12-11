import mpmath as mp, numpy as np, time
mp.mp.dps=20
k=(mp.sqrt(10-2*mp.sqrt(5))-2)/(mp.sqrt(5)-1)
chi=[0,1,1j,-1j,-1]; chib=[0,1,-1j,1j,-1]
f=lambda s:(1-1j*k)/2*mp.dirichlet(s,chi)+(1+1j*k)/2*mp.dirichlet(s,chib)
Z=lambda t: mp.re((5/mp.pi)**((0.5+1j*t)/2)*mp.gamma((1.5+1j*t)/2)*f(0.5+1j*t))*mp.exp(mp.pi*t/4)
T=300; ts=np.arange(0.5,T,0.04); vals=[Z(t) for t in ts]
zs=[]
for i in range(len(ts)-1):
    if vals[i]*vals[i+1]<0:
        zs.append(float(mp.findroot(Z,(ts[i],ts[i+1]),solver='anderson')))
zs=np.array(zs)
NT=lambda T:(T/(2*np.pi))*np.log(5*T/(2*np.pi*np.e))+0.25  # rough count incl. off-line
print('on-line zeros found',len(zs),'; off-line zeros up to',T,': 4 pairs = 8 in strip; rough expected total',NT(T))
np.save('dhzeros.npy',zs)
