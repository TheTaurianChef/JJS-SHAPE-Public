# Sounds -> binary -> "words". 1 = gap wider than average, 0 = tighter.
import json, numpy as np, itertools, collections
from english_words import get_english_words_set
W = {w.lower() for w in get_english_words_set(['web2'], lower=True) if 3 <= len(w) <= 8 and w.isalpha()}
D = json.loads(open("data_inline.js").read()[len("const D="):].rstrip(";"))
rng = np.random.default_rng(11)
A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ.,?!' "  # 32 symbols, 5 bits each
def letters(b): return "".join(A[int("".join(map(str, b[i:i+5])), 2)] for i in range(0, len(b) - 4, 5))
def words_in(t, k=3):
    t = t.lower(); return sorted({t[i:j] for i in range(len(t)) for j in range(i + k, min(len(t), i + 8) + 1) if t[i:j] in W}, key=len, reverse=True)
out = {}
for st in D["sets"]:
    s = np.array(st["s"]); b = (s > 1).astype(int); n = len(b)
    # k-bit words: observed vs expected after shuffling the same bits (keeps the count of 1s, destroys order)
    wk = {}
    for k in (2, 3):
        obs = collections.Counter("".join(map(str, b[i:i+k])) for i in range(n - k + 1))
        sh = collections.Counter()
        for _ in range(400):
            bb = rng.permutation(b); sh.update("".join(map(str, bb[i:i+k])) for i in range(n - k + 1))
        wk[k] = {w: [obs[w], round(sh[w] / 400, 1)] for w in ("".join(p) for p in itertools.product("01", repeat=k))}
    txt = letters(b); found = words_in(txt)
    # how many English words does a random bit string of the same length and same share of 1s give?
    ctrl = [len(words_in(letters(rng.permutation(b)))) for _ in range(300)]
    out[st["name"]] = dict(bits="".join(map(str, b)), words=wk, text=txt, found=found, ctrl_mean=float(np.mean(ctrl)), ctrl_p=float(np.mean(np.array(ctrl) >= len(found))))
    print(st["name"]); print("  3-bit words obs/shuffled:", wk[3]); print("  as letters:", txt)
    print("  English words found:", found, f"| shuffled same bits average {np.mean(ctrl):.1f} words; share of shuffles with at least as many: {out[st['name']]['ctrl_p']:.2f}")
json.dump(out, open("binary.json", "w"))
