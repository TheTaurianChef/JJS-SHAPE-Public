"""The other half: a one-sided (dip) tool (Jason Viera Sr., 2026-12-17 10:58).
Mass balance. Littlewood's lemma: integral_T^{2T} log|zeta(1/2+it)| dt = 2 pi * sum over zeros with beta > 1/2 of
(beta - 1/2) + O(log T)  (>= -O(log T) unconditionally; off-line zeros can only push the mean UP).
Spikes capped by the Hardy-Littlewood 2nd moment: (log|z|)_+ <= (1/2) log(1+|z|^2), Jensen ->
  E (log|zeta|)_+ <= (1/2) log(1 + E|zeta|^2),  E|zeta|^2 ~ log(T/2pi) + 2 gamma - 1  (theorem).
So dip mass  E (log|zeta|)_- = E (log|zeta|)_+ - E log|zeta|  <=  (1/2) log(1 + E|zeta|^2) + (tiny).
Markov: Prob(log|zeta| < -V) <= dip-mass bound / V. Compared with the truth on a grid and with the squared
(Chebyshev on |log zeta|, variance ~ (1/2) log log T) and Cantelli bounds.
Usage: python3 otherhalf.py T W dt"""
import sys, json, math, numpy as np, mpmath as mp
T, W, dt = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
mp.mp.dps = 15
t = np.arange(T, T + W, dt)
Z = np.array([float(mp.siegelz(x)) for x in t]); lz = np.log(np.abs(Z) + 1e-300)
g = 0.5772156649
m2 = math.log(T / (2 * math.pi)) + 2 * g - 1
pos_b = 0.5 * math.log(1 + m2)
var_model = 0.5 * math.log(math.log(T))  # Selberg CLT variance of log|zeta|
pos, neg, mean = np.mean(np.maximum(lz, 0)), np.mean(np.maximum(-lz, 0)), lz.mean()
out = {"T": T, "points": len(t), "E|z|^2_measured": float(np.mean(Z ** 2)), "E|z|^2_theorem": m2,
       "mean_log": float(mean), "spike_mass": float(pos), "dip_mass": float(neg), "spike_bound": pos_b, "var": float(lz.var())}
print(f"T={T:g}, {len(t)} points.  E|zeta|^2 measured {np.mean(Z**2):.3f}, theorem {m2:.3f}")
print(f"mean log|zeta| {mean:+.3f}   spike mass {pos:.3f} (bound {pos_b:.3f})   dip mass {neg:.3f} (bound {pos_b:.3f})")
print(f"variance of log|zeta| {lz.var():.3f} (Selberg model {var_model:.3f})\n")
print(f"{'V':>4} {'truth dip':>10} {'mass-balance':>13} {'chebyshev':>10} {'cantelli':>9} {'gauss model':>12}")
rows = []
for V in (0.5, 1, 1.5, 2, 3, 4, 5, 6):
    tr = float(np.mean(lz < -V)); mb = min(1, pos_b / V)
    ch = min(1, var_model / V ** 2); ca = var_model / (var_model + V ** 2)
    gm = 0.5 * math.erfc(V / math.sqrt(2 * var_model))
    rows.append({"V": V, "truth": tr, "massbal": mb, "cheb": ch, "cantelli": ca, "gauss": gm})
    print(f"{V:4.1f} {tr:10.2e} {mb:13.2e} {ch:10.2e} {ca:9.2e} {gm:12.2e}")
out["tail"] = rows
json.dump(out, open(f"otherhalf_T{int(T)}.json", "w"), indent=1)
