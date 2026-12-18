"""The leak on its own (Jason Viera Sr., 2026-12-17 10:22: "isolate it to find commonality").
leak(t) = |P(t)|^2 - sum_{p<=X} 1/p,  P(t) = sum_{p<=X} p^(-1/2-it)  (steady diagonal pile removed).
Grid t in [T, T+W], step dt. Compared with "same speeds, random start": P_r(t) = sum p^(-1/2) e^(i(theta_p - t log p)),
theta_p random (8 seeds): same frequencies, no arithmetic in the starting angles.
Commonality checked: (1) shape of the leak (sd, skew, spike share); (2) how long it stays correlated in t;
(3) link to the zeros: Z(t) (Hardy's function, |Z| = |zeta(1/2+it)|), its sign changes = zeros;
    corr(leak, log|Z|), leak at zeros vs elsewhere, and Re P vs log|Z| (Selberg: log|zeta| ~ Re sum p^(-1/2-it)).
Usage: python3 leakalone.py T W dt"""
import sys, json, numpy as np, mpmath as mp
T, W, dt = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
mp.mp.dps = 15
t = np.arange(T, T + W, dt)
Z = np.array([float(mp.siegelz(x)) for x in t])
zc = np.nonzero(np.sign(Z[:-1]) != np.sign(Z[1:]))[0]
near = np.zeros(len(t), bool)
for i in zc: near[max(0, i - 1):i + 3] = True   # grid points within ~2 steps of a zero
lz = np.log(np.abs(Z) + 1e-12)
res = {"T": T, "W": W, "dt": dt, "zeros": int(len(zc))}
print(f"T={T:g} window {W:g} step {dt:g}: {len(t)} points, {len(zc)} zeros")
for ex in (0.5, 1.0):
    X = int(T ** ex)
    sv = np.ones(X + 1, bool); sv[:2] = False
    for q in range(2, int(X ** .5) + 1):
        if sv[q]: sv[q*q::q] = False
    ps = np.nonzero(sv)[0].astype(float); a = ps ** -0.5; lp = np.log(ps); diag = np.sum(1 / ps)
    def series(theta):
        out = np.empty(len(t), complex)
        for i in range(0, len(t), 500):
            out[i:i+500] = np.exp(1j * (theta[None, :] - np.outer(t[i:i+500], lp))) @ a
        return out
    def stats(P):
        lk = np.abs(P) ** 2 - diag; s = lk.std()
        ac = [np.corrcoef(lk[:-k], lk[k:])[0, 1] for k in range(1, 200)]
        clen = next((k for k, c in enumerate(ac, 1) if c < 0.2), 200) * dt
        return lk, {"mean": lk.mean(), "sd": s, "skew": float(((lk - lk.mean()) ** 3).mean() / s ** 3),
                    "spike3sd": float(np.mean(lk > lk.mean() + 3 * s)), "corr_len": clen}
    Pp = series(np.zeros(len(ps))); lkp, sp = stats(Pp)
    sp["corr_logZ"] = float(np.corrcoef(lkp, lz)[0, 1]); sp["corr_ReP_logZ"] = float(np.corrcoef(Pp.real, lz)[0, 1])
    sp["leak_at_zeros"] = float(lkp[near].mean()); sp["leak_elsewhere"] = float(lkp[~near].mean())
    sp["ReP_at_zeros"] = float(Pp.real[near].mean()); sp["ReP_elsewhere"] = float(Pp.real[~near].mean())
    rs = []
    for seed in range(8):
        th = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(ps))
        Pr = series(th); lkr, sr = stats(Pr)
        sr["corr_logZ"] = float(np.corrcoef(lkr, lz)[0, 1]); sr["corr_ReP_logZ"] = float(np.corrcoef(Pr.real, lz)[0, 1])
        sr["leak_at_zeros"] = float(lkr[near].mean()); sr["ReP_at_zeros"] = float(Pr.real[near].mean())
        rs.append(sr)
    keys = ["mean", "sd", "skew", "spike3sd", "corr_len", "corr_logZ", "corr_ReP_logZ", "leak_at_zeros", "ReP_at_zeros"]
    print(f"\nX = T^{ex} = {X} ({len(ps)} primes), steady pile sum 1/p = {diag:.3f}")
    print(f"  {'':16} {'primes':>9} {'random start (8 seeds)':>26}")
    for k in keys:
        v = np.array([r[k] for r in rs])
        print(f"  {k:16} {sp[k]:9.3f} {v.mean():14.3f} +- {v.std():.3f}")
    print(f"  (primes: leak elsewhere {sp['leak_elsewhere']:.3f}, Re P elsewhere {sp['ReP_elsewhere']:.3f})")
    res[f"X=T^{ex}"] = {"primes": sp, "random": rs}
json.dump(res, open(f"leakalone_T{int(T)}.json", "w"), indent=1, default=float)
