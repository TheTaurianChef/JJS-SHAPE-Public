"""Cancellation cases (2026-12-18). Inside the split region (T_j(r) = 1), U's labels at r are the kept labels a with T_a(r) = 0
(the ones with T_a(r) = 1 cancel). The canonical carry-back sends all of them to (j, r). The exact gain-loss identity still holds
(Y = j iff Z = 1), but U's region is no longer a full product, so the split label can be FORCED to depend on the rest: forced LOSS.
Fix to test: a GENERAL carry-back, any map that keeps the rest-cell r and sends each U cell at r to some label T has at r
(T at a region cell has j AND the cancelled labels). Search all such maps for one with value_T(phi_* P') >= Hc(U)."""
import itertools, numpy as np, json
exec(open("lemmaE_push.py").read().split("st = {")[0])
cells3 = list(itertools.product(range(3), range(2), range(2)))
st = {"pairs": 0, "canonical_ok": 0, "general_ok": 0, "bound_ok": 0}; bad = []; tbad = []; kinds = {}
for bits in range(1, 2 ** 12):
    T = np.zeros((3, 2, 2), int)
    for k, c in enumerate(cells3): T[c] = (bits >> k) & 1
    S0 = [c for c in cells3 if T[c]]; h0, P0 = Hc(S0); wt = np.zeros(3)
    for i, c in enumerate(S0): wt[c[0]] += P0[i]
    light = [j for j in range(3) if wt[j] <= wt.min() + 1e-4]
    tens_ok = None
    for j in light:
        keep = [a for a in range(3) if a != j]
        if not any(T[a, r0, r1] and T[j, r0, r1] for a in keep for r0 in range(2) for r1 in range(2)): continue
        US = [(ai, r0, r1) for ai, a in enumerate(keep) for r0 in range(2) for r1 in range(2) if (T[a, r0, r1] + T[j, r0, r1]) % 2]
        if not US: res = (True, True, True); 
        else:
            hu, Pu = Hc(US)
            opts = [[(a, c[1], c[2]) for a in range(3) if T[a, c[1], c[2]]] for c in US]
            canon = [(keep[c[0]], c[1], c[2]) if T[keep[c[0]], c[1], c[2]] else (j, c[1], c[2]) for c in US]
            def val(choice):
                push = {}
                for i, t in enumerate(choice): push[t] = push.get(t, 0) + Pu[i]
                Sp = list(push); return value(Sp, np.array([push[t] for t in Sp]))
            cok = val(canon) >= hu - 1e-5
            gok = cok or any(val(ch) >= hu - 1e-5 for ch in itertools.product(*opts))
            res = (cok, gok, hu <= h0 + 1e-5)
        st["pairs"] += 1; st["canonical_ok"] += res[0]; st["general_ok"] += res[1]; st["bound_ok"] += res[2]
        if not res[1]: bad.append((bits, j))
        tens_ok = (tens_ok or False) or bool(res[1])
    if tens_ok is not None:
        st["tensors"] = st.get("tensors", 0) + 1; st["tensor_general_ok"] = st.get("tensor_general_ok", 0) + int(tens_ok)
        if not tens_ok: tbad.append(bits)
    if bits % 1024 == 0: print(bits, st, flush=True)
st = {k: int(v) for k, v in st.items()}
print("DONE", st, "tensors where no tied-lightest label works:", tbad[:20])
json.dump({"stats": st, "general_fail": [list(map(int, b)) for b in bad], "tensor_fail": tbad}, open("lemmaE_cancel.json", "w"))
