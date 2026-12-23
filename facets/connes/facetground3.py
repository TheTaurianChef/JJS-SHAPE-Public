# Heights beyond the 1,500-zero table: use the 22,491 zeros to 20,000 (Jason Viera Sr. & Claude)
exec(open('facetground.py').read().split("out=[]; t0")[0])
Zall=np.load('../halo/zeta_zeros_20000.npy')
import time; out=[]; t0=time.time()
for T in (2000,5000):
    for P,m in ((3001,64),(30011,96),(100003,112)):
        x,w,ev,V=build(P,m,T); zz,imr=zeros_near(x,w,V[:,0],T); g=score(zz,T)
        out.append(dict(T=T,P=P,m=m,ev0=float(ev[0]),ground=g))
        print(f"T={T:5d} P={P:6d} m={m:3d} ({time.time()-t0:3.0f}s) eig {ev[0]:+.1e} | zeta zeros {g['n_zeta']}, transform zeros {g['n_tr']}, median {g['median']:.4f} worst {g['worst']:.4f} chance {g['chance']:.3f}",flush=True)
json.dump(out,open('facetground3.json','w'),indent=1)
