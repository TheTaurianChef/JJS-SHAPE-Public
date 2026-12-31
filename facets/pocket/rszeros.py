import numpy as np, math, time
def theta(t): return t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)+7/(5760*t**3)
def Z(t):
    t=np.atleast_1d(t).astype(float); a=np.sqrt(t/(2*np.pi)); N=np.floor(a).astype(int); M=N.max()
    th=theta(t); s=np.zeros_like(t)
    for n in range(1,M+1):
        m=N>=n; s[m]+=np.cos(th[m]-t[m]*math.log(n))/math.sqrt(n)
    p=a-N; C0=np.cos(2*np.pi*(p*p-p-1/16))/np.cos(2*np.pi*p)
    return 2*s+(-1.0)**(N-1)*a**-0.5*C0
def zeros(T, step=0.01):
    out=[]
    for lo in np.arange(10,T,500.0):
        t=np.arange(lo,min(lo+500,T),step); z=Z(t); i=np.where(np.sign(z[:-1])!=np.sign(z[1:]))[0]
        a=t[i]; b=t[i+1]; fa=z[i]
        for _ in range(30):
            m=(a+b)/2; fm=Z(m); left=np.sign(fm)==np.sign(fa); a=np.where(left,m,a); fa=np.where(left,fm,fa); b=np.where(left,b,m)
        out.append((a+b)/2)
    return np.concatenate(out)
if __name__=="__main__":
    t0=time.time(); T=13000; zz=zeros(T)
    NT=T/(2*np.pi)*np.log(T/(2*np.pi*np.e))+7/8
    print(len(zz),"zeros up to",T,"expected about",round(NT),round(time.time()-t0),"s; first",zz[:3],"5000th",zz[4999])
    np.save("experiments/zeros13000.npy",zz)
