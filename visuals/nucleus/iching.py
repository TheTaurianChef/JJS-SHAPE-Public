# Bits -> I Ching hexagrams (Chinese) -> English names. 6 bits per hexagram, bottom line first, 1 = solid (yang).
import json, numpy as np, collections
TRI = {(1,1,1): 'Qian', (1,1,0): 'Dui', (1,0,1): 'Li', (1,0,0): 'Zhen', (0,1,1): 'Xun', (0,1,0): 'Kan', (0,0,1): 'Gen', (0,0,0): 'Kun'}  # bottom->top
ORD = ['Qian', 'Zhen', 'Kan', 'Gen', 'Kun', 'Xun', 'Li', 'Dui']
KW = {'Qian': [1,25,6,33,12,44,13,10], 'Zhen': [34,51,40,62,16,32,55,54], 'Kan': [5,3,29,39,8,48,63,60], 'Gen': [26,27,4,52,23,18,22,41],
      'Kun': [11,24,7,15,2,46,36,19], 'Xun': [9,42,59,53,20,57,37,61], 'Li': [14,21,64,56,35,50,30,38], 'Dui': [43,17,47,31,45,28,49,58]}  # [upper][lower]
NM = """乾 The Creative|坤 The Receptive|屯 Difficulty at the Beginning|蒙 Youthful Folly|需 Waiting|訟 Conflict|師 The Army|比 Holding Together|小畜 Small Taming|履 Treading|泰 Peace|否 Standstill|同人 Fellowship|大有 Great Possession|謙 Modesty|豫 Enthusiasm|隨 Following|蠱 Repairing the Decayed|臨 Approach|觀 Contemplation|噬嗑 Biting Through|賁 Grace|剝 Splitting Apart|復 Return|無妄 Innocence|大畜 Great Taming|頤 Nourishment|大過 Great Exceeding|坎 The Abyss (Water)|離 The Clinging (Fire)|咸 Influence|恆 Duration|遯 Retreat|大壯 Great Power|晉 Progress|明夷 Darkening of the Light|家人 The Family|睽 Opposition|蹇 Obstruction|解 Deliverance|損 Decrease|益 Increase|夬 Breakthrough|姤 Coming to Meet|萃 Gathering Together|升 Pushing Upward|困 Oppression|井 The Well|革 Revolution|鼎 The Cauldron|震 Thunder|艮 Keeping Still|漸 Development|歸妹 The Marrying Maiden|豐 Abundance|旅 The Wanderer|巽 The Gentle (Wind)|兌 The Joyous (Lake)|渙 Dispersion|節 Limitation|中孚 Inner Truth|小過 Small Exceeding|既濟 After Completion|未濟 Before Completion""".split('|')
assert len(NM) == 64 and sorted(sum(KW.values(), [])) == list(range(1, 65))
def hexa(b6): lo, up = TRI[tuple(b6[:3])], TRI[tuple(b6[3:])]; return KW[up][ORD.index(lo)]
def read(b): return [hexa(b[i:i+6]) for i in range(0, len(b) - 5, 6)]
def slide(b): return collections.Counter(hexa(b[i:i+6]) for i in range(len(b) - 5))
assert hexa([1,0,1,0,1,0]) == 63 and hexa([0,1,0,1,0,1]) == 64 and hexa([1,1,1,0,0,0]) == 11
if __name__ == "__main__":
    bj = json.load(open("binary.json")); rng = np.random.default_rng(5); out = []
    for name, v in bj.items():
        b = [int(c) for c in v["bits"]]; seq = read(b); obs = slide(b); sh = collections.Counter()
        for _ in range(400): sh.update(slide(list(rng.permutation(b))))
        exp = {k: sh[k] / 400 for k in range(1, 65)}
        top = sorted(range(1, 65), key=lambda k: obs[k] - exp[k], reverse=True)
        out.append(dict(name=name, seq=seq, obs={k: obs[k] for k in range(1, 65)}, exp={k: round(exp[k], 1) for k in range(1, 65)}))
        print(name, f"({len(seq)} hexagrams)"); print("  Chinese:", "".join(NM[k-1].split()[0] for k in seq[:24]))
        print("  English:", " / ".join(NM[k-1].split(' ', 1)[1] for k in seq[:8]))
        print("  most over chance (sliding, obs vs shuffled):", [(NM[k-1], obs[k], round(exp[k], 1)) for k in top[:3]])
        print("  most under chance:", [(NM[k-1], obs[k], round(exp[k], 1)) for k in top[-3:]])
    json.dump(dict(names=NM, sets=out), open("iching.json", "w"), ensure_ascii=False)
