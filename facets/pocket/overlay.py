import numpy as np, json, math
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sympy import sieve, perfect_power, isprime
X=1000000; isp=np.zeros(X+5,bool); isp[list(sieve.primerange(2,X+5))]=True
odd=np.arange(5,X,2)
tw=odd[isp[odd]&isp[odd+2]]; ct=odd[(~isp[odd])&(~isp[odd+2])]
Z=np.load("experiments/zeros13000.npy"); Zs=Z[Z<60]
g=np.arange(2,60,0.02)
def spec(ns,w):
    out=np.zeros(len(g),complex); ln=np.log(ns.astype(float))
    for i in range(0,len(ns),20000):
        out+=np.exp(-np.outer(g,ln[i:i+20000]))@ (w[i:i+20000]*ns[i:i+20000]**-0.5) if False else \
             np.exp(-1j*np.outer(g,ln[i:i+20000]))@(w[i:i+20000]/np.sqrt(ns[i:i+20000]))
    return np.abs(out)
# weights: log n; for composite twins subtract local density (moving average over odd n) so the smooth part goes
ind=((~isp[odd])&(~isp[odd+2])).astype(float); k=2001
dens=np.convolve(ind,np.ones(k),mode="same")/np.convolve(np.ones(len(ind)),np.ones(k),mode="same")
ti=(isp[odd]&isp[odd+2]).astype(float); td=np.convolve(ti,np.ones(k),mode="same")/np.convolve(np.ones(len(ti)),np.ones(k),mode="same")
St=spec(odd,(ti-td)*np.log(odd.astype(float)))
bi=(isp[odd]|isp[odd+2]).astype(float); bd=np.convolve(bi,np.ones(k),mode="same")/np.convolve(np.ones(len(bi)),np.ones(k),mode="same")
Sc=spec(odd,(ind-dens)*np.log(odd.astype(float)))
def score(S):
    at=[S[np.argmin(abs(g-z))] for z in Zs]; return float(np.mean(at)/np.median(S))
st,sc=score(St),score(Sc)
# null: random gamma positions of the same count
rng=np.random.default_rng(1)
def null(S): return np.percentile([np.mean(S[rng.integers(0,len(g),len(Zs))])/np.median(S) for _ in range(2000)],[50,99])
nt,nc=null(St),null(Sc)
# correlation of the two spectra's shapes
corr=float(np.corrcoef(St,Sc)[0,1])
Sb=spec(odd,(bi-bd)*np.log(odd.astype(float))); mirror=float(np.corrcoef(Sb,Sc)[0,1]); print('mirror check corr(composite twins, touches-a-prime)=%.4f'%mirror)
# Hermitian: prime-power members of composite twins below 2000
pp=[]
for n in ct[ct<2000]:
    for m in (n,n+2):
        r=perfect_power(int(m))
        if r and isprime(r[0]): pp.append((int(n),int(m),f"{r[0]}^{r[1]}",int(m)**3+1))
share=len(pp)/len(ct[ct<2000])
print("twins",len(tw),"composite twins",len(ct))
print("zero score twins %.2f (null median %.2f, 99%% %.2f); composite twins %.2f (null %.2f, 99%% %.2f); spectra correlation %.2f"%(st,nt[0],nt[1],sc,nc[0],nc[1],corr))
print("prime-power members (Hermitian curve exists) among composite twins below 2000:",len(pp),"of",len(ct[ct<2000]),pp[:10])
# picture
fig,ax=plt.subplots(3,1,figsize=(12,11),gridspec_kw=dict(height_ratios=[1,2.2,1.4]))
a=ax[0]; lim=300
for n in tw[tw<lim]: a.add_patch(plt.Rectangle((n,0.55),2,0.35,color="#d1495b"))
for n in ct[ct<lim]: a.add_patch(plt.Rectangle((n,0.1),2,0.35,color="#2e86ab"))
for n,m,s,_ in pp:
    if n<lim: a.text(m+1,-0.02-0.09*(m%3==0),s,fontsize=7,ha="center",va="top")
a.set_xlim(0,lim); a.set_ylim(-0.3,1); a.set_yticks([0.27,0.72]); a.set_yticklabels(["composite twins","twin primes"])
a.set_title("Twin primes (red) and composite twins (blue) up to 300; labels: prime powers, where a Hermitian curve exists")
a=ax[1]
a.plot(g,St/np.median(St),color="#d1495b",lw=1,label="twin primes (density removed)")
a.plot(g,Sc/np.median(Sc),color="#2e86ab",lw=1,label="composite twins (density removed)")
for z in Zs: a.axvline(z,color="0.5",lw=0.6,ls=":")
a.set_xlabel("height γ (dotted lines: Riemann zeros)"); a.set_ylabel("spectrum / median"); a.legend(loc="upper right")
a.set_title(f"Spectra up to {X:,}: zero score twins {st:.2f}, composite twins {sc:.2f} (chance ≈ {nt[0]:.2f}); the two curves correlate {corr:.2f}")
a=ax[2]; qs=[q for q in range(2,40) if isprime(q) or (perfect_power(q) and isprime(perfect_power(q)[0]))]
cols=["#d1495b" if (isp[q] and (isp[q-2] or isp[q+2])) else "#2e86ab" if (q%2 and not isp[q]) else "0.6" for q in qs]
a.bar(range(len(qs)),[math.log10(q**3+1) for q in qs],color=cols); a.set_xticks(range(len(qs))); a.set_xticklabels(qs,fontsize=8)
a.set_ylabel("log10 points = log10(q³+1)"); a.set_xlabel("q (prime or prime power: the only q with a Hermitian curve)")
a.set_title("Hermitian curve point counts q³+1: twin-prime members red, odd prime powers (composite) blue, others grey")
plt.tight_layout(); import os; os.makedirs("../jjs-shape-public/docs/overlay",exist_ok=True)
plt.savefig("../jjs-shape-public/docs/overlay/overlay.png",dpi=130)
json.dump(dict(twins=len(tw),comp=len(ct),score_tw=st,score_ct=sc,null_tw=list(nt),null_ct=list(nc),corr=corr,pp=pp,pp_share=share),open("experiments/overlay.json","w"),indent=1)
