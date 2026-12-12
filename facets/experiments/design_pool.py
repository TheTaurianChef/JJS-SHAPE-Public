import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys; sys.path.insert(0,_os.path.join(_HERE,'..')); import design as D
def pool(rng,k=60,n=6): return [D.designed_positions(n,1.0,rng) for _ in range(k)]
