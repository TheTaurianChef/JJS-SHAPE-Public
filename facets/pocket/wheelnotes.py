"""Wheel notes of the twin facet (31 Dec 2026): project D onto spoke blocks mod q; compare with random grids. See notes."""
import numpy as np, json, sys, time
sys.argv, xs = sys.argv[:1], [float(v) for v in sys.argv[1:]] or [4e6, 4e7]
exec(open("experiments/liftfacet.py").read().split("out = {}")[0])   # reuse primes(), build()
def blocks(P, q):
    r = P % q; cls = np.unique(r)
    U = np.stack([(r == c).astype(float) for c in cls], 1); U /= np.sqrt(U.sum(0)); return U
def notes(X, U):
    K = U.T @ X @ U; ek = np.linalg.eigvalsh(K)
    L = X - U @ K @ U.T; el = np.linalg.eigvalsh(L)
    return ek, float(np.max(np.abs(el)))
out = {}
for x in xs:
    t0 = time.time(); P, H, F = build(int(x)); row = dict(primes=len(P))
    rng = np.random.default_rng(5); nulls = []
    for k in range(40):
        R = (rng.random(F.shape) < np.clip(F, 0, 1)).astype(float); R = np.triu(R) + np.triu(R, 1).T; nulls.append(R)
    for q in (30, 210):
        U = blocks(P, q); nb = U.shape[1]
        nk = [notes(R - F, U) for R in nulls]
        nk_top = np.array([np.max(np.abs(a)) for a, _ in nk]); nl = np.array([b for _, b in nk])
        nk_sorted = np.array([np.sort(a) for a, _ in nk])
        def z(v, arr): return float((v - arr.mean()) / arr.std())
        r = dict(spokes=nb)
        eH, _ = notes(H, U); eHc, _ = notes(H - H.mean(), U)
        r["raw_H_block_notes_top3"] = [float(v) for v in np.sort(np.abs(eHc))[::-1][:3]]
        r["raw_H_block_vs_chance_z"] = z(float(np.max(np.abs(eHc))), nk_top)
        for name, t in [("real", 1.0), ("tip3", 0.97), ("tip10", 0.90)]:
            ek, lt = notes(H - t * F, U)
            # which block note moved most, in null sd units, per sorted position
            zs = (np.sort(ek) - nk_sorted.mean(0)) / nk_sorted.std(0)
            ones = U.sum(1); ones /= np.linalg.norm(ones)
            one_note = float(ones @ (H - t * F) @ ones)
            one_null = np.array([ones @ (R - F) @ ones for R in nulls])
            r[name] = dict(block_top_z=z(float(np.max(np.abs(ek))), nk_top), max_abs_z_any_block=float(np.max(np.abs(zs))),
                           allones_z=z(one_note, one_null), leftover_top=lt, leftover_z=z(lt, nl))
        row["mod" + str(q)] = r
    row["seconds"] = round(time.time() - t0); out[str(int(x))] = row
    print(json.dumps({str(int(x)): row}, indent=1), flush=True)
json.dump(out, open("experiments/wheelnotes.json", "w"), indent=1)
