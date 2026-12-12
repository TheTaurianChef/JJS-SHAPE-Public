import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
# zeros of L(s, chi_-4) on the critical line, from its completed function (independent of the builder)
import mpmath as mp, numpy as np
mp.mp.dps=20
def Lambda(t):
    s=mp.mpc(0.5,t)
    L=mp.power(4,-s)*(mp.zeta(s,0.25)-mp.zeta(s,0.75))
    return (mp.mpf(4)/mp.pi)**((s+1)/2)*mp.gamma((s+1)/2)*L
def Z(t):
    v=Lambda(t); return float(mp.re(v))
ts=np.arange(0.5,620,0.04); vals=[Z(t) for t in ts]
zs=[]
for i in range(len(ts)-1):
    if vals[i]==0 or vals[i]*vals[i+1]<0:
        zs.append(float(mp.findroot(lambda t: mp.re(Lambda(t)), (ts[i],ts[i+1]), solver='illinois')))
zs=np.array(zs); np.save(_os.path.join(_HERE,'lchi4_zeros.npy'),zs)
# check imaginary part ~ 0 (completed function is real on the line) and the count against N(T)
print(len(zs),'zeros; first',np.round(zs[:5],6))
T=600; print('count to 600:',np.sum(zs<T),' expected ~',round(T/np.pi*np.log(4*T/(2*np.pi*np.e))/2+0.0,1))
print('max |Im Lambda| / |Lambda| sample:',max(abs(float(mp.im(Lambda(t)))/max(1e-30,abs(float(mp.re(Lambda(t)))))) for t in (3.1,50.7,333.3)))
