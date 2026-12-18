"""Cubes (Z(t) by fast Riemann-Siegel, rsz.py, checked against mpmath to <5e-4) (Jason Viera Sr., 2026-12-17 14:06): "take a facet, give it a value and calculate, replicate that as a cube so
each cube does the work, then have many cubes."  One cube = one block of the critical line [T, T+W] holding ~Nz zeros.
Each cube computes, on its own:
  zeros    sign changes of Hardy's Z(t)
  K(d)     negative moment (1/W) int |zeta|^(-d) dt, d = 0.5, 0.75, 0.9 (grid + exact spike area at each zero) = [[K]]
  slope    dip-tail slope: least-squares slope of log D(V) for V = 2..5 (1 = simple zeros, 0.5 = double)
  mass     mean log|zeta|, dip mass, spike mass, proven cap 1/2 log(1 + log(T/2pi) + 2gamma - 1)
  auc      signed prime sum Re P with primes <= sqrt T: chance a point at a zero scores lower than a point away
Cubes run in parallel (multiprocessing); results reduced into one table.  Usage: python3 cubes.py"""
import json, math, sys, time, numpy as np
from rsz import Z as rsZ
from multiprocessing import Pool
def primes(N):
    sv = np.ones(N + 1, bool); sv[:2] = False
    for q in range(2, int(N ** .5) + 1):
        if sv[q]: sv[q*q::q] = False
    return np.nonzero(sv)[0].astype(float)
def auc(pos, neg):
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
def cube(args):
    T, Nz = args; t0 = time.time()
    sp = 2 * math.pi / math.log(T / (2 * math.pi)); W = Nz * sp; dt = sp / 30
    t = np.arange(T, T + W, dt); Z = rsZ(t); lz = np.log(np.abs(Z) + 1e-300)
    zc = np.nonzero(np.sign(Z[:-1]) != np.sign(Z[1:]))[0]; dZ = np.abs((Z[zc + 1] - Z[zc]) / dt)
    keep = np.ones(len(t), bool)
    for i in zc: keep[max(0, i - 1):i + 3] = False
    K = {}
    for d in (0.5, 0.75, 0.9):
        K[str(d)] = float((np.sum(np.abs(Z[keep]) ** -d) * dt + np.sum(2 * (2 * dt) ** (1 - d) / ((1 - d) * dZ ** d))) / W)
    Vs = np.array([2, 2.5, 3, 3.5, 4, 4.5, 5]); D = np.array([np.mean(lz < -v) for v in Vs]); ok = D > 0
    slope = float(-np.polyfit(Vs[ok], np.log(D[ok]), 1)[0]) if ok.sum() >= 3 else float("nan")
    cap = 0.5 * math.log(1 + math.log(T / (2 * math.pi)) + 2 * 0.5772156649 - 1)
    near = np.zeros(len(t), bool); far = np.ones(len(t), bool)
    for i in zc: near[max(0, i - 1):i + 3] = True; far[max(0, i - 5):i + 7] = False
    ps = primes(int(T ** 0.5)); a = ps ** -0.5; lp = np.log(ps); R = np.empty(len(t))
    for i in range(0, len(t), 500): R[i:i+500] = (np.exp(-1j * np.outer(t[i:i+500], lp)) @ a).real
    return {"T": T, "W": W, "points": len(t), "zeros": int(len(zc)), "K": K, "slope": slope,
            "mean_log": float(lz.mean()), "dip_mass": float(np.mean(np.maximum(-lz, 0))),
            "spike_mass": float(np.mean(np.maximum(lz, 0))), "cap": cap,
            "auc_sqrtT": auc(-R[near], -R[far]) if far.sum() and near.sum() else float("nan"),
            "min_dZ_scaled": float(dZ.min() / math.log(T)) if len(dZ) else float("nan"), "secs": time.time() - t0}
if __name__ == "__main__":
    heights = [10 ** (3 + k / 2) for k in range(13)]
    jobs = [(T * (1 + 0.01 * k), 60) for T in heights for k in range(4)]
    with Pool(2) as pool:
        res = []
        for r in pool.imap_unordered(cube, jobs):
            res.append(r); print(f"cube T={r['T']:.3g}: {r['zeros']} zeros, K(.75)={r['K']['0.75']:.2f}, slope {r['slope']:.2f}, auc {r['auc_sqrtT']:.2f}, {r['secs']:.0f}s", flush=True)
    res.sort(key=lambda r: r["T"]); json.dump(res, open("cubes.json", "w"), indent=1)
