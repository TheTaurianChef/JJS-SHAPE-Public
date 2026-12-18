"""Lemma E at 3x3x2, map at site 1 (3 -> 2), split type (kernel of full weight). Which supports are closed by the support-only,
weight-free arguments of the 3x2x2 proof? (2026-12-18)
 R  : some X2 value unused -> shape fits 3x2x2 (U too): proved case.     A2: a label (X1 value) unused -> split it, U = T.
 A4 : rest on a line (X3 constant, or X2 constant) -> two-site case, value = (w + w') I(X1; X_free) and U's X1 is binary (I <= 1);
      T has a pair differing in X1 and X_free (I = 1) or all cells share one rest-cell.  [when X2 constant: rest-cells on X3 only]
 A5 : two labels whose slices are the same single rest-cell (proportional over any field) -> collapse, data processing."""
import itertools, json, collections
cells = list(itertools.product(range(3), range(3), range(2)))
stat = collections.Counter(); left = []
for bits in range(1, 1 << 18):
    S = [c for k, c in enumerate(cells) if (bits >> k) & 1]
    if len({c[1] for c in S}) < 3: stat["R"] += 1; continue
    if len({c[0] for c in S}) < 3: stat["A2"] += 1; continue
    if len({c[2] for c in S}) == 1: stat["A4"] += 1; continue      # X2 takes 3 values here, so only X3 can be constant
    sl = [frozenset(c[1:] for c in S if c[0] == x) for x in range(3)]
    if any(len(sl[a]) == 1 and sl[a] == sl[b] for a, b in itertools.combinations(range(3), 2)): stat["A5"] += 1; continue
    stat["left"] += 1; left.append(bits)
print(dict(stat))
json.dump(left, open("lemmaE_332_hand_left.json", "w"))
# A1' (weight-free capacity): U is 2x3x2 so cut-wise I1 <= 1, I2 <= log2 3, I3 <= 1. A 'Latin certificate' in T: permutations
# s, t of {0,1,2} with s(k) != t(k) for all k and cells (s(k), k, 0), (t(k), k, 1) all in T. Uniform P on these 6 cells: every cut
# is deterministic, I1 = log2 3 >= 1, I2 = log2 3, I3 = 1, so value_T >= the cut-wise cap of U for ANY weights.
perms = list(itertools.permutations(range(3)))
certs = []
for s in perms:
    for t in perms:
        if all(s[k] != t[k] for k in range(3)):
            m = 0
            for k in range(3): m |= 1 << cells.index((s[k], k, 0)); m |= 1 << cells.index((t[k], k, 1))
            certs.append(m)
left2 = [b for b in left if not any((b & m) == m for m in certs)]
print("Latin certificates:", len(certs), "| closed by A1':", len(left) - len(left2), "| still left:", len(left2))
json.dump(left2, open("lemmaE_332_hand_left.json", "w"))
