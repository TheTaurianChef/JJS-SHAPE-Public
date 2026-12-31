import gmpy2, json, time, sys
from gmpy2 import mpz, iroot, is_prime, next_prime, gcd
def prev_prime(n):
    n-=1
    while n>1 and not is_prime(n): n-=1
    return n
B=10**5; prim=mpz(1); p=mpz(2)
while p<B: prim*=p; p=next_prime(p)
def smooth(ps, lim):
    out=[mpz(1)]
    for q in ps:
        new=[]
        for x in out:
            y=x
            while y<=lim: new.append(y); y*=q
        out=new
    return out
def three_consec(x):
    r=iroot(x,3)[0]; c=next_prime(r-1)
    for cand in (c, prev_prime(c)):
        if cand<5: continue
        a=prev_prime(cand); b=next_prime(cand)
        if a*cand*b==x: return (int(a),int(cand),int(b))
    return None
res={}; t0=time.time()
for q,ps,e in [(3,[2,3],300),(5,[2,3,5],100),(7,[2,3,5,7],50)]:
    S=smooth(ps,mpz(10)**e); hits=[]; full=0
    for s in S:
        if s%q: continue
        x=s-1
        if x<105: continue
        if x>10**15 and gcd(x,prim)!=1: continue
        full+=1
        t=three_consec(x)
        if t: hits.append([t[0],t[1],t[2],int(s)])
    res[q]={"smooth_up_to":"10^%d"%e,"smooth_numbers":len(S),"full_tests":full,"seeds_that_land_on_q":hits,"seconds":round(time.time()-t0)}
    print(q,res[q],flush=True)
json.dump(res,open("experiments/landon2.json","w"),indent=1)
