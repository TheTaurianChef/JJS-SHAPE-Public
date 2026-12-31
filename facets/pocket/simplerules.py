import numpy as np, json
def possible(g1,g2,q):
    return any(r%q and (r-g1)%q and (r+g2)%q and ((r-g1)*r*(r+g2)+1)%q==0 for r in range(q))
N=10**7; s=np.ones(N,bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
P=np.flatnonzero(s).astype(np.int64)
out={}
for q in (3,5,7):
    pats=[(g1,g2) for g1 in range(2,13,2) for g2 in range(2,13,2)]
    never=[f"{g1},{g2}" for g1,g2 in pats if not possible(g1,g2,q)]
    bad=[(a,b) for a in range(q) for b in range(q) if not possible(a,b,q)]
    c=P[1:-1]; g1=(c-P[:-2]); g2=(P[2:]-c); keep=c>q
    imp=np.array([not possible(int(x),int(y),q) for x,y in zip(g1[keep]%q,g2[keep]%q)]) if False else None
    badset=set(bad); m=np.array([((int(x)%q,int(y)%q) in badset) for x,y in zip(g1[keep],g2[keep])])
    # sanity: when the rule says impossible, q really never divides
    div=((P[:-2]*c%q)*P[2:]%q+1)%q==0
    out[q]=dict(gap_residue_pairs_impossible=len(bad),of_pairs=q*q,patterns_settled=len(never),of_patterns=36,
               patterns=never,share_of_seeds_below_1e7=float(m.mean()),rule_violations=int((div[keep]&m).sum()))
    print(q,out[q]["patterns_settled"],"of 36; seeds covered",round(out[q]["share_of_seeds_below_1e7"],4),"violations",out[q]["rule_violations"],flush=True)
json.dump(out,open("experiments/simplerules.json","w"),indent=1)
