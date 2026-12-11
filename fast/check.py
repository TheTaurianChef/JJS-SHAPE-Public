import numpy as np, math, time, sys
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','weil')); sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import fastbuild as fb, fixedw
N=510510; w=0.5/math.log(N); D0=[d for d in range(1,N+1) if N%d==0]
t=time.time(); D,L,Q,G,U,ph=fb.build(D0,w,fb.plateau(0.7)); print('fast build',round(time.time()-t,1),'s')
fixedw.PROFILE=fb.plateau(0.7); t=time.time(); D2,L2,Q2,G2,_,_=fixedw.build(N,w,D0); print('old build',round(time.time()-t,1),'s')
print('max entry difference',np.abs(Q-Q2).max(),' scale',np.abs(Q).max(),' smallest fast/old',fb.smallest(Q,G),fb.smallest(Q2,G2))
