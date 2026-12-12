import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np
sys.path.insert(0,_HERE); sys.path.insert(0,_os.path.join(_HERE,'..'))
import hecke as H, zside as Zs, design as D, pside as P
LN,WT=H.gaussian_powers(3e6,4)
zeta=Zs.Z.copy(); lz=np.load(_os.path.join(_HERE,'lchi4_zeros40.npy'))
rng=np.random.default_rng(2)
for T in (40.0,80.0,120.0,160.0):
    for w in (1.0,0.6):
        x=D.designed_positions(5,w,rng)
        Q,G=H.build(x,w,T,0,LN,WT)
        Zs.Z=np.sort(np.concatenate([zeta[zeta<460],lz])); Qz=Zs.form([(x,T)],w); Zs.Z=zeta
        print(f"T={T:5.0f} w={w}: max|Q_primes - Q_zeros| {np.abs(Q-Qz).max():.1e} (entries up to {np.abs(Q).max():.2f}); room primes {P.room(Q,G):.4f}  zeros {P.room(Qz,G):.4f}",flush=True)
