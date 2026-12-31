from sympy import prevprime, nextprime, factorint, primerange
import json, time
def nxt(s):
    a = prevprime(s) if s > 2 else 1; N = a*s*nextprime(s)+1
    while N % 2 == 0: N //= 2
    return max(factorint(N)) if N > 1 else 2
t0=time.time(); down=0; tot=0; drops=[]
for s in primerange(3, 20000):
    q = nxt(s); tot += 1
    if q < s: down += 1; drops.append((s,q)) if len(drops)<15 else None
out={"one_step_share_down":down/tot,"primes_tested":tot,"dickman_rho3":0.0486,"first_drops":drops}
loops=0; esc=0; loopsets={}
for s0 in primerange(3, 2000):
    s=s0; seen={s}
    while s < 10**6:
        s = nxt(s)
        if s in seen:
            loops += 1; key=tuple(sorted(x for x in seen if x<10**6))[:3]; loopsets[str(s)]=loopsets.get(str(s),0)+1; break
        seen.add(s)
    else: esc += 1
out.update(walks=loops+esc, looped=loops, escaped_past_1e6=esc, loop_entry_points=loopsets, seconds=round(time.time()-t0))
print(json.dumps(out,indent=1)); json.dump(out,open("experiments/seedrocket.json","w"),indent=1)
