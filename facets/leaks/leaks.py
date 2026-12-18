"""Do the block leaks cancel? (Jason Viera Sr., 2026-12-17: "take the leaks, put them in a list, see if any cancel")

P(t) = sum_{p <= X} p^(-1/2 - it), split into doubling blocks B_j = sum over p in (2^j, 2^(j+1)].
Heights t random in [T, 2T]. s^2 = sum 1/p = mean |P|^2 (diagonal).

Part 1, cancellation: on average, and at the spikes (|P|^2 > c s^2), compare |P|^2 with sum_j |B_j|^2.
  ratio ~ 1  -> cross terms (block against block) cancel; the leaks disagree.
  ratio > 1  -> blocks line up; the leaks add.
Part 2, tail bounds for Prob(|P| > V), each a valid (model) bound:
  whole2 : 2nd moment + Chebyshev            s^2 / V^2              (the step that loses in hearing/hlfam)
  wholeK : best k-th moment of the whole sum  (1 + X^k/T) k! s^(2k) / V^(2k)
  blocks : split V across blocks (V_j), each block uses its own best k (short blocks allow large k
           because (2^(j+1))^k stays below T), union over blocks; block with V_j > its max size costs 0.
  truth  : measured share;  gauss: exp(-V^2/s^2) (independent-arrows model).
The (1 + N/T) factor is the Montgomery-Vaughan mean value theorem with constant 1 (a model of the provable bound).
Usage: python3 leaks.py T X samples [seed]"""
import sys, json, math, numpy as np
T, X = float(sys.argv[1]), int(sys.argv[2])
S = int(sys.argv[3]); seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
rng = np.random.default_rng(seed)
sv = np.ones(X + 1, bool); sv[:2] = False
for q in range(2, int(X ** .5) + 1):
    if sv[q]: sv[q*q::q] = False
ps = np.nonzero(sv)[0].astype(float)
a = ps ** -0.5; ln = np.log(ps)
blk = np.floor(np.log2(ps)).astype(int)  # p in [2^j, 2^(j+1)) ; 2 -> block 1
J = sorted(set(blk)); starts = [int(np.argmax(blk == j)) for j in J]
s2 = float(np.sum(a ** 2)); sj2 = np.array([np.sum(a[blk == j] ** 2) for j in J])
cap = np.array([np.sum(a[blk == j]) for j in J]); top = np.array([2.0 ** (j + 1) for j in J])
t = rng.uniform(T, 2 * T, S)
B = np.zeros((S, len(J)), complex)
for i in range(0, S, 1000):
    E = np.exp(-1j * np.outer(t[i:i+1000], ln)) * a
    B[i:i+1000] = np.add.reduceat(E, starts, axis=1)
P = B.sum(1); m = np.abs(P) ** 2; d = np.sum(np.abs(B) ** 2, 1)
Bm = np.zeros((S, len(J)), complex)
for i in range(0, S, 1000):
    E = np.exp(2j * np.pi * rng.random((min(1000, S - i), len(ps)))) * a
    Bm[i:i+1000] = np.add.reduceat(E, starts, axis=1)
Pm = Bm.sum(1); mm = np.abs(Pm) ** 2; dm = np.sum(np.abs(Bm) ** 2, 1)
out = {"T": T, "X": X, "samples": S, "primes": len(ps), "blocks": len(J), "s2": s2}
print(f"T={T:g} X={X} primes={len(ps)} blocks={len(J)} samples={S} s^2={s2:.4f} mean|P|^2={m.mean():.4f}")
print("\nPart 1: |P|^2 / sum|B_j|^2  (1 = leaks cancel, >1 = leaks add)")
rows = []
for c in (0, 2, 4, 6, 8, 10):
    sel = m > c * s2
    if sel.sum() < 5: break
    r = m[sel].mean() / d[sel].mean()
    # alignment: mean cosine between each block and the total, weighted by |B_j|
    al = np.real(np.sum(B[sel] * np.conj(P[sel])[:, None], 1)) / (np.abs(P[sel]) * np.sum(np.abs(B[sel]), 1))
    sm = mm > c * s2
    rr = mm[sm].mean() / dm[sm].mean() if sm.sum() else float("nan")
    alm = (np.real(np.sum(Bm[sm] * np.conj(Pm[sm])[:, None], 1)) / (np.abs(Pm[sm]) * np.sum(np.abs(Bm[sm]), 1))).mean() if sm.sum() else float("nan")
    rows.append({"c": c, "n": int(sel.sum()), "ratio": r, "align": float(al.mean()),
                 "model_n": int(sm.sum()), "model_ratio": rr, "model_align": float(alm)})
    print(f"  |P|^2 > {c:2d} s^2: primes n={sel.sum():6d} ratio={r:5.2f} align={al.mean():.3f} | "
          f"independent-arrows model n={sm.sum():6d} ratio={rr:5.2f} align={alm:.3f}")
out["cancel"] = rows
def kbound(sig2, N, V):
    best = sig2 / V ** 2 * (1 + N / T)
    for k in range(2, 200):
        if k * math.log(N) > math.log(T) + 30: break
        lb = math.log1p(N ** k / T) + math.lgamma(k + 1) + k * math.log(sig2) - 2 * k * math.log(V)
        best = min(best, math.exp(lb))
    return min(best, 1.0)
def blockbound(V):
    best = 1.0
    for alpha in (0.5, 0.75, 1.0, 1.5):
        w = sj2 ** (alpha / 2); w = w / w.sum()
        tot = 0.0
        for jj in range(len(J)):
            Vj = V * w[jj]
            if Vj >= cap[jj]: continue
            tot += kbound(sj2[jj], top[jj], Vj)
        best = min(best, tot)
    return best
def splitbound(V):
    best = 1.0
    for c in range(1, len(J)):
        ss, sl = sj2[:c].sum(), sj2[c:].sum(); Ns = top[c - 1]
        for eta in np.linspace(0.02, 0.6, 30):
            b = kbound(ss, Ns, V * (1 - eta)) + kbound(sl, X, V * eta)
            best = min(best, b)
    return best
print("\nPart 2: Prob(|P| > V), V^2 = v s^2")
print(f"  {'v':>4} {'truth':>10} {'gauss':>10} {'whole2':>10} {'wholeK':>10} {'blocks':>10} {'split':>10} {'model':>10}")
tail = []
for v in (2, 3, 4, 5, 6, 7, 8, 10, 12):
    V = math.sqrt(v * s2)
    row = {"v": v, "truth": float(np.mean(m > V ** 2)), "gauss": math.exp(-v),
           "whole2": min(1, 1 / v * (1 + X / T)), "wholeK": kbound(s2, X, V), "blocks": blockbound(V),
           "split": splitbound(V), "model": float(np.mean(mm > V ** 2))}
    tail.append(row)
    print(f"  {v:4d} {row['truth']:10.2e} {row['gauss']:10.2e} {row['whole2']:10.2e} {row['wholeK']:10.2e} {row['blocks']:10.2e} {row['split']:10.2e} {row['model']:10.2e}")
out["tail"] = tail
json.dump(out, open(f"leaks_T{T:.0e}_X{X}.json".replace("+", ""), "w"), indent=1)
