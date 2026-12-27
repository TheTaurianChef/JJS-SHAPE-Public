"""Score the pre-registered predictions P1-P4 (notes/2026-12-27-balance.md, 'Higher up') on windows 13, 29, 53, 97."""
import json, math, numpy as np
D={l:json.load(open(f'experiments/balance_{l}.json')) for l in (13,29,53,97)}
isp=lambda n: n>1 and all(n%q for q in range(2,int(n**.5)+1))
order=['2','3','4','5','7','8','9','11','13']
res={}
for l,d in D.items():
    r={}
    r['share2']=d['shares']['2']; r['B_over_pole']=d['B']/d['pole']; r['P1']=bool(0.95<=d['shares']['2']<=1 and d['B']/d['pole']<=0.10)
    # P2 staircase
    seen=set(); news=[]
    for k in range(5):
        sh=d['higher'][str(k)]['shares']; now={c for c,v in sh.items() if v>=0.01}
        news.append(sorted(now-seen,key=int)); seen|=now
    pred=[['2'],['3'],['4'],['5'],['7']]; ok=sum(a==b for a,b in zip(news,pred))
    r['newcomers']=news; r['P2_steps_ok']=ok; r['P2']=ok>=4
    r['closure_higher']=[d['higher'][str(k)].get('closure') for k in range(5)]
    # P3 monotone in n for n <= l/2
    ns=sorted((int(n) for n in d['shares'] if int(n)<=l/2)); sh=[d['shares'][str(n)] for n in ns]
    viol=[(ns[i],ns[i+1]) for i in range(len(ns)-1) if not sh[i+1]<sh[i]]
    r['P3_violations']=viol; r['P3']=len(viol)==0; r['P3_ns']=ns
    res[l]=r
# frozen quadratic from window 29 (n<=14), descriptive miss at 53/97
d=D[29]; ns=[n for n in sorted(int(x) for x in d['shares']) if n<=14]
x=np.log(ns); y=np.log10([d['shares'][str(n)] for n in ns]); cf=np.polyfit(x,y,2)
for l in (53,97):
    ns2=[n for n in sorted(int(k) for k in D[l]['shares']) if n<=14]
    miss=[float(math.log10(D[l]['shares'][str(n)])-np.polyval(cf,math.log(n))) for n in ns2]
    res[l]['frozen_curve_miss_log10']=dict(zip(map(str,ns2),[round(m,2) for m in miss]))
res['frozen_quadratic_coeffs']=cf.tolist()
# P4 comb score
for l,d in D.items():
    L=math.log(l); J=len(d['bands']['2']); sc={}
    def comb(prof,p):
        js=[j for j in range(3,J)]
        on=[j for j in js if min(abs(j-k*L/math.log(p)) for k in range(1,J))<=0.5]
        a=np.abs(np.array(prof)); base=np.mean(a[3:]); return float(np.mean(a[on])/base) if on and base>0 else float('nan')
    for p in (2,3,5,7):
        prof=d['bands'][str(p)]
        own=comb(prof,p); other=[comb(prof,q) for q in (2,3,5,7) if q!=p]
        sc[p]=dict(own=round(own,3),others=[round(o,3) for o in other],owns=bool(own>=1.5 and all(own>o for o in other)))
    # where is the band mass of each prime (share of |contribution| in bands >= 3)
    for p in (2,3,5,7):
        a=np.abs(np.array(d['bands'][str(p)])); sc[p]['mass_above_band2']=float(a[3:].sum()/a.sum())
    res[l]['P4']=sc; res[l]['P4_pass']=sum(v['owns'] for v in sc.values())>=3
for l in (13,29,53,97):
    r=res[l]; print(f"window {l}: P1 {r['P1']} (2's share {r['share2']:.4f}, B/pole {r['B_over_pole']:.4f}) | P2 {r['P2']} newcomers {r['newcomers']} | P3 {r['P3']} viol {r['P3_violations']} | P4 {r['P4_pass']}")
    print('   P4 comb scores:',{p:(v['own'],v['others'],round(v['mass_above_band2'],4)) for p,v in r['P4'].items()})
    if 'frozen_curve_miss_log10' in r: print('   frozen-29 curve miss (log10):',r['frozen_curve_miss_log10'])
    print('   higher closure:',r['closure_higher'])
json.dump(res,open('experiments/balance_high_eval.json','w'),indent=1,default=str)
