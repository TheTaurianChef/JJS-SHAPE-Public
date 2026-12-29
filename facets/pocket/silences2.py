# Is the rests' balancing (negative correlation of consecutive silences) small-prime structure? Raise the model's sieve level.
import numpy as np
N = 10**9; C2 = 0.6601618158; rng = np.random.default_rng(5)
real = np.load("experiments/silences_real.npy")
def stats(g, x):
    u = g / (np.log(x)**2 / (2 * C2)); return [np.corrcoef(u[:-L], u[L:])[0, 1] for L in (1, 2, 3, 5, 10)]
isp = np.ones(1001, bool); isp[:2] = False
for i in range(2, 32):
    if isp[i]: isp[i*i::i] = False
for Y in (50, 200, 1000):
    ok = np.ones(N + 3, bool); ok[:11] = False; ls = [l for l in np.nonzero(isp)[0] if l <= Y]
    for l in ls: ok[0::l] = False; ok[l - 2::l] = False
    for l in ls:
        if l >= 11: ok[l] = True if False else ok[l]
    cand = np.nonzero(ok[:N - 1])[0].astype(np.int64); del ok
    rho = 0.5 * np.prod([1 - 2 / l for l in ls if l > 2])
    p = 2 * C2 / np.log(cand.astype(float))**2 / rho
    print(f"Y={Y}: max keep-prob {p.max():.2f} (capped at 1)", end="; ")
    f = cand[rng.random(len(cand)) < np.minimum(1, p)]; f = f[f > 10**6]
    c = stats(np.diff(f), f[:-1].astype(float))
    print(f"model sieved to {Y}: lags 1,2,3,5,10 = " + " ".join(f"{v:+.4f}" for v in c), flush=True)
# real, same range (> 1e6) for fairness
import numpy as np
