import mpmath as mp, numpy as np
mp.mp.dps=15
Z=[float(mp.zetazero(k).imag) for k in range(1,401)]
np.save('zeros.npy',np.array(Z))
