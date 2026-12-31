from sympy import prevprime, nextprime, factorint, primerange
import json, time, math
def nxt(s):
    a = prevprime(s) if s > 2 else 1; N = a*s*nextprime(s)+1
    while N % 2 == 0: N //= 2
    return max(factorint(N)) if N > 1 else 2
t0=time.time(); ratios=[]; loops=0; esc=0; maxsteps=0
starts=list(primerange(3,10**4))
for s0 in starts:
    s=s0; seen={s}; k=0
    while s < 10**7:
        q=nxt(s); ratios.append(math.log(q)/math.log(s)); s=q; k+=1
        if s in seen: loops+=1; break
        seen.add(s)
    else: esc+=1
    maxsteps=max(maxsteps,k)
    if time.time()-t0>480: break
import statistics as st
out=dict(starts_done=loops+esc, looped=loops, escaped_past_1e7=esc, max_steps=maxsteps,
         mean_log_ratio=st.mean(ratios), heuristic_3_times_golomb_dickman=3*0.62433, steps=len(ratios), seconds=round(time.time()-t0))
print(json.dumps(out,indent=1)); json.dump(out,open("experiments/seedrocket2.json","w"),indent=1)
