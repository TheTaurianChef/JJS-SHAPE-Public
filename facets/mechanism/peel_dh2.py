import mpmath as mp, json
mp.mp.dps=20
exec(open('peel_dh.py').read().split("T=np.arange")[0])
z=mp.findroot(lambda s: F(s,0.5), mp.mpc(0.808,85.70)); a=0.5
last=None
for k in range(1,400):
    a2=0.5+k*0.0005
    try: z2=mp.findroot(lambda s: F(s,a2), z)
    except Exception: break
    if abs(z2.real-0.5)<1e-6: print(f'pair 1 (t~85.7) is off the line for a < {a2:.4f} (collides on the line at t = {float(z2.imag):.4f})'); break
    z,last=z2,a2
# two on-line zeros just above the collision at a=1 (pure note)
t=mp.linspace(84,88,400); v=[mp.re(F(mp.mpc(0.5,x),1.0)) for x in t]
print('pure note zeros near there:',[float(t[i]) for i in range(len(t)-1) if v[i]*v[i+1]<0])
# second pair between 100 and 130 at a=1/2: scan |F| minima off the line
best=[]
for tt in [100+0.25*i for i in range(121)]:
    for sg in (0.6,0.7,0.8,0.9):
        try:
            zz=mp.findroot(lambda s: F(s,0.5), mp.mpc(sg,tt))
            if 0.52<zz.real<1.2 and 100<zz.imag<130 and all(abs(zz-b)>1e-6 for b in best): best.append(zz)
        except Exception: pass
print('off-line zeros (right of the line) at a=1/2 between 100 and 130:',[mp.nstr(b,10) for b in best])
json.dump(dict(pair1_leaves_below=last,second=[str(b) for b in best]),open('peel_dh2.json','w'))
