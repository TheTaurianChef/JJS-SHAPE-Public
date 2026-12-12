import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import numpy as np, mpmath as mp
mp.mp.dps=40
def Lam(t):
    s=mp.mpc(0.5,t); L=mp.power(4,-s)*(mp.zeta(s,0.25)-mp.zeta(s,0.75))
    return (mp.mpf(4)/mp.pi)**((s+1)/2)*mp.gamma((s+1)/2)*L
z=np.load(_os.path.join(_HERE,'lchi4_zeros.npy')); out=[]
for t0 in z[z<460]:
    out.append(float(mp.findroot(lambda t: mp.re(Lam(t)), mp.mpf(t0))))
out=np.array(out); np.save(_os.path.join(_HERE,'lchi4_zeros40.npy'),out); print(len(out),'refined; max shift',np.abs(out-z[z<460]).max(),'; distinct',len(np.unique(np.round(out,8))))
