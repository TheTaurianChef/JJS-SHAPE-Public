# Products p x q sitting next to a prime: pq - 2 prime. Row by row vs Hardy-Littlewood. (Jason Viera Sr., 29 Dec 2026)
import numpy as np
N = 10**7; z = 215
isp = np.ones(N + 1, bool); isp[:2] = False
for i in range(2, int(N**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
P = np.nonzero(isp)[0]
C2 = np.prod([(p*(p-2))/((p-1)**2) for p in P[1:200000]])
t = np.arange(2, N + 1, dtype=float); lt = np.log(t)
rows = []
for p in P[(P > z) & (P <= int(N**0.5))]:
    qs = P[(P >= p) & (P <= N // p)]
    act = int(isp[p * qs - 2].sum())
    T = t[p - 2: N // p - 1]                       # t from p to N/p
    exp = 2 * C2 * (p - 1) / (p - 2) * np.sum(1 / (np.log(T) * np.log(p * T)))
    rows.append((p, len(qs), act, exp))
R = np.array(rows, float); act, exp = R[:, 2], R[:, 3]
zr = (act - exp) / np.sqrt(exp)
print(f"rows (primes p from {z} to sqrt N): {len(R)};  products checked: {int(R[:,1].sum())}")
print(f"TOTAL next to a prime: actual {int(act.sum())}, Hardy-Littlewood {exp.sum():.0f}, miss {(act.sum()-exp.sum())/exp.sum()*100:+.2f}%")
print(f"per-row miss: rms {np.sqrt((zr**2).mean()):.3f} sigma (1 = coin-flip noise), mean {zr.mean():+.3f}")
tot_z = (act.sum() - exp.sum()) / np.sqrt(exp.sum())
print(f"total miss {tot_z:+.2f} sigma;  if rows were independent noise, total would be ~ +-1;  ratio rms(row)*sqrt(rows)/|total dev| ...")
# do rows cancel? compare spread of partial sums of the row errors against a random walk
err = act - exp; cs = np.cumsum(err); rw = np.sqrt(np.cumsum(exp))
print("partial sums of row errors, as multiples of random-walk size:", [round(float(cs[i]/rw[i]), 2) for i in np.linspace(0, len(cs)-1, 8).astype(int)])
