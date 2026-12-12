import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np, json, math
sys.path.insert(0,_os.path.join(_HERE,'..')); import zside as Zs, design as D, pside as P
import scipy.linalg as la
rng=np.random.default_rng(9); n=6; rows=[]
def parts_zero(x,w,T,c,S):
    """split c^T Q c over zeros: in window, edge (window to window+3 spacings), far."""
    dens=np.log(T/(2*np.pi))/(2*np.pi); B=np.pi/w; Zall=Zs.Z; out=[]
    for sel in (np.abs(Zall-T)<B, (np.abs(Zall-T)>=B)&(np.abs(Zall-T)<B+3/dens), np.abs(Zall-T)>=B+3/dens):
        Zs.Z=Zall[sel]; Q=Zs.form([(x,T)],w); out.append(c@Q@c); Zs.Z=Zall
    return out
for i in range(300):
    T=rng.uniform(1000,1900); x,w=D.facet_one_surplus(T,n,rng)
    G=Zs.gram([(x,T)],w); S=Zs.whiten(G); Q=Zs.form([(x,T)],w)
    e,V=la.eigh(S.T@Q@S); c0=S@V[:,0]; room=e[0]
    # silent direction: least heard by the in-window zeros
    B=np.pi/w; Zall=Zs.Z; Zs.Z=Zall[np.abs(Zall-T)<B]; Qin=Zs.form([(x,T)],w); Zs.Z=Zall
    ei,Vi=la.eigh(S.T@Qin@S); s=S@Vi[:,0]
    pc=parts_zero(x,w,T,c0,S); ps=parts_zero(x,w,T,s,S)
    # prime side split for c0: pole, arch, -log(pi) G, prime
    Qp,Gp=P.build(x,w,T); dl=np.sort(x)[:,None]-np.sort(x)[None,:]
    A,Bb=P.AB(w,T); pole=A*Bb*(np.exp(-dl/2)+np.exp(dl/2))
    ud,inv=np.unique(np.round(np.abs(dl),12),return_inverse=True)
    ar=np.array([P.arch(s_,w,T) for s_ in ud])[inv].reshape(n,n)
    lg=-math.log(math.pi)*Gp; pr=Qp-pole-ar-lg
    # c0 is in zside ordering (x sorted already by construction)
    pp=[c0@M@c0 for M in (pole,ar,lg,pr)]
    zin=np.sort(Zall[np.abs(Zall-T)<B+1]); dens=np.log(T/(2*np.pi))/(2*np.pi)
    rows.append(dict(T=T,room=room,c0_in=pc[0],c0_edge=pc[1],c0_far=pc[2],silent_room=s@Q@s,s_in=ps[0],s_edge=ps[1],s_far=ps[2],
                     pole=pp[0],arch=pp[1],logpi=pp[2],prime=pp[3],gap=np.diff(zin).min()*dens,nin=int(np.sum(np.abs(Zall-T)<B))))
    if (i+1)%100==0: print(i+1,'done',flush=True)
json.dump(rows,open(_os.path.join(_HERE,'silent.json'),'w'))
R={k:np.array([r[k] for r in rows]) for k in rows[0]}
def sh(a,b): return np.median(a/b)
print("weakest direction: median shares of its room -> in-window zeros %.2f, edge zeros %.2f, far zeros %.2f"%(sh(R['c0_in'],R['room']),sh(R['c0_edge'],R['room']),sh(R['c0_far'],R['room'])))
print("silent direction: in-window share %.3f, edge %.2f, far %.2f; silent room / weakest room median %.2f"%(sh(R['s_in'],R['silent_room']),sh(R['s_edge'],R['silent_room']),sh(R['s_far'],R['silent_room']),np.median(R['silent_room']/R['room'])))
print("prime side, weakest direction (medians, in units of its room): pole %.1f, archimedean %.1f, -log(pi) term %.1f, primes %.1f"%tuple(np.median(R[k]/R['room']) for k in ('pole','arch','logpi','prime')))
o=np.argsort(R['room'])[:10]
print("weakest 10 rooms",np.round(R['room'][o],3).tolist())
print("  edge share",np.round(R['c0_edge'][o]/R['room'][o],2).tolist())
print("  in-window share",np.round(R['c0_in'][o]/R['room'][o],2).tolist())
print("corr(log room, log edge part)",round(np.corrcoef(np.log(R['room']),np.log(np.abs(R['c0_edge'])+1e-12))[0,1],2),
      "| corr(log room, log in part)",round(np.corrcoef(np.log(R['room']),np.log(np.abs(R['c0_in'])+1e-12))[0,1],2))
