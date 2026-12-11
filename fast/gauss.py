import math
def primes(n):
    s=bytearray([1])*(n+1); s[0]=s[1]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=bytearray(len(s[i*i::i]))
    return [i for i in range(n+1) if s[i]]
def factor(m,ps):
    f={}
    for p in ps:
        if p*p>m: break
        while m%p==0: f[p]=f.get(p,0)+1; m//=p
    if m>1: f[m]=f.get(m,0)+1
    return f
for n in [1000,10000,100000]:
    ps=primes(int(n**.5)+2); inert=[p for p in primes(n) if p%4==3]
    val={}; size=0.0
    # one Gaussian integer per class up to units: a>0, b>=0, norm <= n.  Smith: det[gcd] = product of the Gaussian totient Phi(alpha)
    for a in range(1,int(n**.5)+1):
        for b in range(0,int((n-a*a)**.5)+1):
            Nm=a*a+b*b
            if Nm<=1: continue
            g=math.gcd(a,b); Phi_f={}   # prime factorisation of Phi(alpha) as an integer
            ph=Nm; num={}; den={}
            for q,e in factor(Nm,ps).items():
                if q==2: num[2]=num.get(2,0)+e; den.setdefault(2,0); den[2]+=1; continue      # (1+i): norm 2, Phi factor (1-1/2)
                if q%4==3:   # inert: q^2 | Nm with e even; prime of norm q^2
                    # Phi gets q^(e) * (1 - 1/q^2) = q^(e-2) (q^2-1)
                    num[q]=num.get(q,0)+e-2
                    for r,k in factor(q*q-1,ps).items(): num[r]=num.get(r,0)+k
                else:        # split q = pi * pibar
                    both = (g%q==0)
                    num[q]=num.get(q,0)+e-(2 if both else 1)
                    for r,k in factor(q-1,ps).items(): num[r]=num.get(r,0)+k*(2 if both else 1)
            if 2 in den: num[2]=num.get(2,0)-1
            for r,k in num.items():
                if k>0: val[r]=val.get(r,0)+k; size+=k*math.log(r)
    caught=sum(1 for p in inert if val.get(p,0)>0); tgt=sum(math.log(p) for p in inert)
    print(f'Gaussian window, norm <= {n:>6}: inert primes caught {caught}/{len(inert)} (largest caught {max([p for p in inert if val.get(p,0)>0] or [0])}) | log det {size:,.0f} vs target {tgt:,.0f} -> {size/tgt:.0f}x too big')
