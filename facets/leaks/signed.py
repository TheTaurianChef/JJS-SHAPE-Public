"""Keep the sign (Jason Viera Sr., 2026-12-17 10:49): use Re P(t) instead of |P(t)|^2.
Part A (finding zeros): grid t in [T, T+W]; zeros from sign changes of Z(t). AUC = chance that a point at a zero scores
  lower (Re P) / higher (|P|^2 leak) than a point away from zeros. 0.5 = blind, 1.0 = perfect. X = T^0.25 .. T^1.
Part B (cost of proof): one-sided dip tail Prob(Re P < -V), V in units of sigma = sqrt(sum 1/p / 2), heights random in
  [T, 2T]. Bounds using only moments whose length fits the mean value theorem (X^k <= T):
    chebyshev: sigma^2/V^2 (squared, two-sided, the old step);  cantelli: sigma^2/(sigma^2+V^2) (signed, same budget);
    moment: best E(Re P)^(2k)/V^(2k), k! (2k)!/(2^k k!)-style Gaussian moments with (1+X^k/T) (model, as leaks.py).
Usage: python3 signed.py"""
import json, math, numpy as np, mpmath as mp
mp.mp.dps = 15
def primes(N):
    sv = np.ones(N + 1, bool); sv[:2] = False
    for q in range(2, int(N ** .5) + 1):
        if sv[q]: sv[q*q::q] = False
    return np.nonzero(sv)[0].astype(float)
def P_of(t, ps, theta=None):
    a = ps ** -0.5; lp = np.log(ps); out = np.empty(len(t), complex)
    th = np.zeros(len(ps)) if theta is None else theta
    for i in range(0, len(t), 500):
        out[i:i+500] = np.exp(1j * (th[None, :] - np.outer(t[i:i+500], lp))) @ a
    return out
def auc(pos, neg):  # chance a pos score > a neg score
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
res = {}
T, W, dt = 10000.0, 200.0, 0.05
t = np.arange(T, T + W, dt)
Z = np.array([float(mp.siegelz(x)) for x in t])
zc = np.nonzero(np.sign(Z[:-1]) != np.sign(Z[1:]))[0]
near = np.zeros(len(t), bool)
for i in zc: near[max(0, i - 1):i + 3] = True
far = np.ones(len(t), bool)
for i in zc: far[max(0, i - 4):i + 6] = False
print(f"A. finding zeros, T={T:g}: {len(zc)} zeros, {near.sum()} points at zeros, {far.sum()} points away")
print(f"  {'X':>10} {'signed Re P':>12} {'squared leak':>13} {'random start, signed':>21}")
res["A"] = []
for ex in (0.25, 0.5, 0.75, 1.0):
    X = int(T ** ex); ps = primes(X); P = P_of(t, ps); s2 = np.sum(1 / ps)
    a_signed = auc(-P.real[near], -P.real[far]); a_sq = auc((np.abs(P[near]) ** 2), (np.abs(P[far]) ** 2))
    rr = [auc(-(q := P_of(t, ps, np.random.default_rng(k).uniform(0, 2 * np.pi, len(ps)))).real[near], -q.real[far]) for k in range(4)]
    res["A"].append({"X": X, "signed": a_signed, "squared": a_sq, "random_signed": rr})
    print(f"  T^{ex:<4}={X:5d} {a_signed:12.3f} {a_sq:13.3f} {np.mean(rr):15.3f} +- {np.std(rr):.3f}")
print("\nB. dip tail Prob(Re P < -V), heights random in [T,2T]")
rng = np.random.default_rng(5); res["B"] = []
for T2, X in ((1e6, 1000), (1e6, 1000000)):
    ps = primes(X); s2 = np.sum(1 / ps); sig = math.sqrt(s2 / 2)
    tt = rng.uniform(T2, 2 * T2, 60000); R = P_of(tt, ps).real
    print(f"  T={T2:g} X={X} sigma={sig:.3f}")
    print(f"    {'V/sigma':>7} {'truth dip':>10} {'truth spike':>11} {'gauss':>9} {'chebyshev':>10} {'cantelli':>9} {'best moment':>11}")
    for v in (1, 1.5, 2, 2.5, 3, 3.5):
        V = v * sig
        dip = np.mean(R < -V); spk = np.mean(R > V); g = 0.5 * math.erfc(v / math.sqrt(2))
        ch = min(1, 1 / v ** 2 * (1 + X / T2)); ca = min(1, (1 + X / T2) / ((1 + X / T2) + v ** 2))
        best = ch
        for k in range(2, 60):
            if k * math.log(X) > math.log(T2) + 30: break
            lb = math.log1p(X ** k / T2) + math.lgamma(2 * k + 1) - k * math.log(2) - math.lgamma(k + 1) - 2 * k * math.log(v)
            best = min(best, math.exp(lb))
        best = min(best, ca)
        res["B"].append({"T": T2, "X": X, "v": v, "dip": dip, "spike": spk, "gauss": g, "cheb": ch, "cantelli": ca, "best": best})
        print(f"    {v:7.1f} {dip:10.2e} {spk:11.2e} {g:9.2e} {ch:10.2e} {ca:9.2e} {best:11.2e}")
json.dump(res, open("signed.json", "w"), indent=1, default=float)
