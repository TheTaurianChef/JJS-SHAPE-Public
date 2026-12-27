"""Zeros of W(s) = sum_p ((p^3 - 2pi)/theta(t))^(c*(s-1)), theta = Riemann-Siegel theta(t), s = sigma + i t. c = 1 or e^(i pi/4)."""
import numpy as np, json
from math import pi
from scipy.optimize import minimize
th=lambda t: t/2*np.log(t/(2*pi))-t/2-pi/8+1/(48*t)+7/(5760*t**3)
P=np.array([2,3,5,7,11,13,17,19,23,29.])
def W(sig,t,c):
    a=(P[:,None,None]**3-2*pi)/th(t)[None]
    return (np.exp(c*(sig+1j*t-1)[None]*np.log(a.astype(complex)))).sum(0)
out={}
for name,c in (('plain',1.0),('45deg',np.exp(1j*pi/4))):
    S,T=np.meshgrid(np.linspace(-3,4,351),np.linspace(10,100,4501))
    A=np.abs(W(S,T,c)); zs=[]
    loc=(A[1:-1,1:-1]<A[:-2,1:-1])&(A[1:-1,1:-1]<A[2:,1:-1])&(A[1:-1,1:-1]<A[1:-1,:-2])&(A[1:-1,1:-1]<A[1:-1,2:])
    for i,j in zip(*np.nonzero(loc)):
        x0=[S[i+1,j+1],T[i+1,j+1]]
        f=lambda v: abs(W(np.array([[v[0]]]),np.array([[v[1]]]),c)[0,0])**2
        r=minimize(f,x0,method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-24,'maxiter':4000})
        if r.fun<1e-14 and -3<r.x[0]<4 and 10<r.x[1]<100: zs.append((round(r.x[0],6),round(r.x[1],6)))
    zs=sorted(set(zs)); re=np.array([z[0] for z in zs]) if zs else np.array([np.nan])
    out[name]=zs
    print(name,'zeros found:',len(zs),'| real parts: mean %.3f  min %.3f  max %.3f  share within 0.25 of 1: %.2f  of 1/2: %.2f'%(re.mean(),np.nanmin(re) if zs else np.nan,np.nanmax(re) if zs else np.nan,np.mean(abs(re-1)<.25),np.mean(abs(re-.5)<.25)))
json.dump(out,open('experiments/jasonW.json','w'))
