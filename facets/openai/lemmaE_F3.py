"""Lightest-label rule over F_3 (2026-12-18). 3x2x2 tensors with entries in F_3, equal cut weights, split site 0 (dim 3 -> 2).
Split maps (images of the three labels pairwise independent) in the basis made of the two KEPT labels' images: up to scalars that
leave supports unchanged, U_0 = T_a + c0 T_j and U_1 = T_b + c1 T_j (mod 3) with c0, c1 in {1, 2}: 4 maps per split label j.
Over F_3 cancellation depends on the coefficients (T_a(r) + c T_j(r) = 0 mod 3). Rule: for the LIGHTEST j under P*, every one of its
4 maps must satisfy Hc(supp U) <= Hc(supp T). Random sample. Usage: python3 lemmaE_F3.py SEED COUNT"""
import itertools, numpy as np, json, sys
exec(open("lemmaE_push.py").read().split("st = {")[0])
dims = (3, 2, 2); cells = list(itertools.product(*[range(d) for d in dims]))
seed, count = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(seed)
st = {"tensors": 0, "light_all_maps_ok": 0, "heavy_all_maps_ok": 0, "maps_checked": 0, "map_fail_light": 0}; fails = []
for t in range(count):
    dens = rng.uniform(0.2, 0.8); T = np.where(rng.random(dims) < dens, rng.integers(1, 3, dims), 0)
    if not T.any(): continue
    S = [c for c in cells if T[c]]; h0, P = Hc(S); wt = np.zeros(3)
    for i, c in enumerate(S): wt[c[0]] += P[i]
    def all_ok(j):
        a, b = [x for x in range(3) if x != j]; good = True
        for c0 in (1, 2):
            for c1 in (1, 2):
                U0 = (T[a] + c0 * T[j]) % 3; U1 = (T[b] + c1 * T[j]) % 3
                US = [(0, r0, r1) for r0 in range(2) for r1 in range(2) if U0[r0, r1]] + [(1, r0, r1) for r0 in range(2) for r1 in range(2) if U1[r0, r1]]
                hu = Hc(US)[0] if US else 0.0
                if hu > h0 + 1e-5: good = False
        return good
    light = [j for j in range(3) if wt[j] <= wt.min() + 1e-4]
    lok = any(all_ok(j) for j in light); hok = all_ok(int(np.argmax(wt)))
    st["tensors"] += 1; st["light_all_maps_ok"] += lok; st["heavy_all_maps_ok"] += hok
    if not lok: fails.append(dict(T=T.flatten().tolist(), wt=wt.round(4).tolist(), h0=round(h0, 4)))
    if (t + 1) % 200 == 0: print(t + 1, {k: int(v) for k, v in st.items()}, flush=True)
st = {k: int(v) for k, v in st.items()}; print("DONE", st)
json.dump({"stats": st, "fails": fails}, open(f"lemmaE_F3_s{seed}.json", "w"))
