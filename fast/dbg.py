import numpy as np, math
exec(open('bank.py').read().split("W=4.0")[0])
g=Z[4]
for b in [None,0.52,0.6]:
    u=np.linspace(8,16,8000); S=signal(u,None if b is None else (b,g)); S0=signal(u,None)
    print(b, 'max change in signal from planting', np.abs(S-S0).max())
x=np.exp(16.0); print('expected size of planted change at x=e^16:', abs(term(x,complex(0.52,g))/2+term(x,complex(0.48,g))/2-term(x,complex(0.5,g)))/math.sqrt(x))
