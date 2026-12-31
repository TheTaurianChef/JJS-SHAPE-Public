from sympy import prevprime, nextprime, factorint
import json
def step(s, pick):
    a = prevprime(s) if s > 2 else 1
    N = a * s * nextprime(s) + 1
    while N % 2 == 0 and N > 1: N //= 2
    f = factorint(N)
    return (min(f) if pick == "small" else max(f)), N
out = {}
for start in (5, 11):
    for pick in ("small", "large"):
        s = start; seq = [s]; seen = {s: 0}; cyc = None
        for i in range(60):
            s, N = step(s, pick); seq.append(int(s))
            if s in seen: cyc = (seen[s], i + 1); break
            seen[s] = i + 1
            if s > 10**12: break
        planted = sorted(p for p in set(seq) if p < 100)
        out[f"start {start}, {pick} factor"] = {"seeds": seq[:40], "steps": len(seq) - 1, "cycle (first seen, again at step)": cyc,
                                               "primes below 100 planted": planted}
print(json.dumps(out, indent=1)); json.dump(out, open("experiments/seedwalk.json", "w"), indent=1)
