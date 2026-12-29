# Door two: count the products and subtract them. (Jason Viera Sr., 29 Dec 2026)
import numpy as np, sys
sys.argv = ["x"]
src = open("experiments/steer.py").read().split("N = 10**7")[0]; exec(src.replace("cache=True", "cache=False"))
N = 10**7
spf, mu, om = basics(N + 2)
k = np.minimum(om, 3).astype(int)     # 1 = prime, 2 = two primes, 3 = three or more
k[:2] = 0
a, b = k[3:N + 1], k[5:N + 3]
print("theta | share of steered twin sum by type of (n, n+2) | twin share: as is, minus 2-prime terms, minus 2- and 3-prime terms")
for th in (0.3, 0.4, 0.5, 0.6):
    D = int(round(N ** th)); w = steer(N, D, mu); prod = w[3:N + 1] * w[5:N + 3]; T = prod.sum()
    M = np.zeros((4, 4))
    for i in range(1, 4):
        for j in range(1, 4): M[i, j] = prod[(a == i) & (b == j)].sum() / T
    tw = M[1, 1]
    no2 = prod[(a != 2) & (b != 2)].sum(); tw2 = prod[(a == 1) & (b == 1)].sum() / no2
    print(f"{th:.2f}  P-P {M[1,1]:.3f}  P-2 {M[1,2]+M[2,1]:.3f}  2-2 {M[2,2]:.3f}  P-3 {M[1,3]+M[3,1]:.3f}  2-3 {M[2,3]+M[3,2]:.3f}  3-3 {M[3,3]:.3f}"
          f"  | twins {tw:.3f} -> {tw2:.3f} -> {1.0:.3f}", flush=True)
# how big each pair-type is vs the twins, at theta = 1/2, in counts
D = int(round(N ** 0.5)); w = steer(N, D, mu); prod = w[3:N + 1] * w[5:N + 3]
print("theta 1/2, raw weighted totals: twins", round(prod[(a==1)&(b==1)].sum()), " touching a 2-prime number", round(prod[(a==2)|(b==2)].sum()),
      " rest (3+)", round(prod[((a==3)|(b==3))&(a!=2)&(b!=2)].sum()))
