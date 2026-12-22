import mpmath as mp, numpy as np, json, sys
mp.mp.dps=18
def th(t): return mp.jtheta(3,0,mp.e**(-mp.pi*t))
def Lam(s,k):
    return mp.quad(lambda t: (th(t)**k-1)*(t**(s-1)+t**(k/mp.mpf(2)-s-1)),[1,2,6,mp.inf])-1/s-1/(k/mp.mpf(2)-s)
# sanity: floor 2 = 4 zeta(s) L(s,chi_-4)
s=mp.mpc(0.7,3.3); print('check floor 2:',mp.nstr(Lam(s,2),10),' vs ',mp.nstr(mp.pi**-s*mp.gamma(s)*4*mp.zeta(s)*mp.dirichlet(s,[0,1,0,-1]),10))
out={}
TMAX=float(sys.argv[1]) if len(sys.argv)>1 else 30
for k in (2,3,4):
    c=k/4.0; ts=np.arange(0.5,TMAX,0.1)
    v=[mp.re(Lam(mp.mpc(c,t),k)) for t in ts]
    on=[]
    for i in range(len(ts)-1):
        if v[i]*v[i+1]<0: on.append(float(mp.findroot(lambda t: mp.re(Lam(mp.mpc(c,t),k)),(ts[i],ts[i+1]),solver='anderson')))
    off=[]
    for sg in np.arange(c+0.1,c+1.31,0.15):
        for t0 in np.arange(1.0,TMAX,0.8):
            try: z=mp.findroot(lambda s: Lam(s,k),mp.mpc(sg,t0))
            except Exception: continue
            if z.real>c+1e-6 and 0.5<z.imag<TMAX and abs(Lam(z,k))<1e-8 and all(abs(z-w)>1e-6 for w in off): off.append(z)
    off=sorted(off,key=lambda z:float(z.imag))
    out[k]=dict(line=c,on=on,off=[(float(z.real),float(z.imag)) for z in off])
    print(f'floor {k} (mirror line Re s = {c}): {len(on)} zeros ON the line below {TMAX}; {len(off)} zeros to the right of it (each has a mirror twin on the left):',flush=True)
    for z in off[:12]: print(f'     {float(z.real):.5f} + {float(z.imag):.4f} i')
json.dump(out,open('towerzeros.json','w'),indent=1)
