import numpy as np, scipy.linalg as la
from weil import Fhat, matrices
Z=np.load('zeros.npy'); a=2.0; N=8
Q,C0,parts=matrices(a,N)
F=np.array([Fhat(k,a,Z) for k in range(1,N+1)])
Qz=2*np.real(F@F.conj().T)   # both signs of gamma
print(np.round(Q[:3,:3],6)); print(np.round(Qz[:3,:3],6))
print('diff max',np.abs(Q-Qz).max())
