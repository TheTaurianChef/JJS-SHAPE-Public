"""Wave matrix + chained data chunks + failure memory (2026-12-15, Jason Viera Sr.: "build a matrix of values and set each
pattern to a wave. Pass that wave and its pattern to the next. Then chain the patterns and create a passable data chunk to
each next call. Store the sequence of failures and use it to identify similarities in the next run and record it.")
Each call handles one segment (length 5). It builds a MATRIX: one row per candidate zero (dip of the tapered prime sum,
primes <= 1e4), columns = features (depth, width, agreement with the 1e3 signal, gap to neighbours) + the WAVE (signal on
+-0.6 around the dip, normalised). The CHUNK passed from call to call carries the ledger, the previous segment's waves, and
the FAILURE LIBRARY. A candidate whose wave is close (cosine >= threshold) to a stored failure wave is flagged doubtful and
re-checked with primes <= 1e5 on its own little window. After each run, failures are labelled with an outside check (the
true zero list, standing in for Hardy Z sign checks) and stored with their waves, in sequence.
Run 1 (1000-1100) only learns; runs 2 (1100-1200) and 3 (1200-1300) use the library, compared with no library and with
uniform 1e5.  Usage: python3 wave_chain.py"""
import json, numpy as np
exec(open('adaptive.py').read().split('def expected')[0].split('"""', 2)[2])
SEG = 5; W = np.linspace(-0.6, 0.6, 31)
def signal(t, X):
    ln, L = lam(X); w = L*np.exp(-ln/2)*(1-ln/np.log(X))**2
    return np.cos(np.outer(t, ln)) @ w
def matrix(a, b, X=10**4):
    t = np.arange(a-1, b+1, 0.02); S = signal(t, X); S3 = signal(t, 10**3)
    i = np.where((S[1:-1] < S[:-2]) & (S[1:-1] < S[2:]))[0] + 1
    i = i[(t[i] >= a) & (t[i] < b)]
    d3 = t[1:-1][(S3[1:-1] < S3[:-2]) & (S3[1:-1] < S3[2:])]
    rows = []
    for k in i:
        x = t[k]; wave = np.interp(x + W, t, S); wave = (wave - wave.mean())/(wave.std() + 1e-9)
        depth = (np.median(S) - S[k])/S.std(); half = np.sum(S[max(0, k-40):k+40] < S[k] + 0.5*S.std())*0.02
        agree = np.min(np.abs(d3 - x)) if len(d3) else 9
        rows.append(dict(x=float(x), feat=[float(depth), float(half), float(agree)], wave=wave))
    for j, r in enumerate(rows):
        r['feat'].append(min([abs(r['x'] - s['x']) for s in rows if s is not r] or [9]))
    return rows
def refine(x):
    t = np.arange(x-1, x+1, 0.02); S = signal(t, 10**5)
    d = t[1:-1][(S[1:-1] < S[:-2]) & (S[1:-1] < S[2:])]
    return [float(v) for v in d if abs(v - x) <= 0.6]
def failed(x, zs):
    near = zs[np.abs(zs - x) < 0.6]
    return (np.min(np.abs(zs - x)) >= 0.2) or len(near) >= 2      # false dip, or a merged pair
def run(a0, a1, chunk, use_library, thr=0.9):
    found, cost, flagged, flag_hits = [], 0, 0, 0
    nref = len(lam(10**5)[0])*2
    for a in range(a0, a1, SEG):
        M = matrix(a, a+SEG); cost += len(lam(10**4)[0])*SEG
        lib = np.array([f['wave'] for f in chunk['failures']]) if chunk['failures'] else None
        for r in M:
            doubt = False
            if use_library and lib is not None:
                sim = float(np.max(lib @ r['wave'])/len(W)); doubt = sim >= thr
            if doubt:
                flagged += 1; cost += nref
                flag_hits += int(failed(r['x'], Z))
                found += refine(r['x'])
            else:
                found.append(r['x'])
        chunk['prev_waves'] = [r['wave'] for r in M]                  # pass the waves on
        chunk['ledger'] = chunk.get('ledger', 0) + len(M)
    found = sorted(set(round(f, 2) for f in found))
    zs = Z[(Z > a0) & (Z < a1)]; fa = np.array(found)
    rec = float(np.mean([np.min(np.abs(fa - g)) < .2 for g in zs])); pre = float(np.mean([np.min(np.abs(zs - e)) < .2 for e in fa]))
    return dict(recall=rec, precision=pre, cost=cost, flagged=flagged, flagged_true_failures=flag_hits)
def learn(a0, a1, chunk, tag):
    for a in range(a0, a1, SEG):
        for r in matrix(a, a+SEG):
            if failed(r['x'], Z): chunk['failures'].append(dict(run=tag, x=r['x'], feat=r['feat'], wave=r['wave']))
chunk = dict(failures=[], prev_waves=[], ledger=0)
out = {}
print("run 1 (1000-1100): no library, learning only")
out['run1'] = run(1000, 1100, chunk, False); print("  ", out['run1'])
learn(1000, 1100, chunk, 1); print(f"   failures stored: {len(chunk['failures'])}")
for tag, (a0, a1) in ((2, (1100, 1200)), (3, (1200, 1300))):
    base = run(a0, a1, dict(failures=[], prev_waves=[]), False)
    withlib = run(a0, a1, chunk, True)
    ln5 = len(lam(10**5)[0]); fa = []
    for a in range(a0, a1, SEG):
        t = np.arange(a-1, a+SEG+1, 0.02); S = signal(t, 10**5)
        d = t[1:-1][(S[1:-1] < S[:-2]) & (S[1:-1] < S[2:])]; fa += [v for v in d if a <= v < a+SEG]
    zs = Z[(Z > a0) & (Z < a1)]; fa = np.array(fa)
    uni = dict(recall=float(np.mean([np.min(np.abs(fa - g)) < .2 for g in zs])),
               precision=float(np.mean([np.min(np.abs(zs - e)) < .2 for e in fa])), cost=ln5*(a1-a0))
    out[f'run{tag}'] = dict(no_library=base, with_library=withlib, uniform_1e5=uni)
    print(f"run {tag} ({a0}-{a1}):\n   no library  {base}\n   with library {withlib}\n   uniform 1e5  {uni}")
    learn(a0, a1, chunk, tag); print(f"   failures stored so far: {len(chunk['failures'])}")
# record: how similar are failures across runs (sequence memory)
F = chunk['failures']; runs = sorted(set(f['run'] for f in F)); sims = {}
for r1 in runs:
    for r2 in runs:
        if r2 <= r1: continue
        A = np.array([f['wave'] for f in F if f['run'] == r1]); B = np.array([f['wave'] for f in F if f['run'] == r2])
        sims[f'{r1}-{r2}'] = float(np.mean(np.max(B @ A.T, axis=1))/len(W))
feats = np.array([f['feat'] for f in F])
out['failure_record'] = dict(count=len(F), mean_features=dict(zip(['depth', 'width', 'agree_1e3', 'gap'], feats.mean(0).round(3).tolist())),
                             cross_run_best_similarity=sims)
print("failure record:", out['failure_record'])
json.dump(out, open('wave_chain.json', 'w'), indent=1)
json.dump([dict(run=f['run'], x=f['x'], feat=f['feat']) for f in F], open('wave_chain_failures.json', 'w'), indent=1)
# base rate: share of ALL candidate dips that fail, vs share of FLAGGED dips that fail
allr = [r for a in range(1100, 1300, SEG) for r in matrix(a, a+SEG)]
base_rate = float(np.mean([failed(r['x'], Z) for r in allr]))
fl = out['run2']['with_library']['flagged'] + out['run3']['with_library']['flagged']
hits = out['run2']['with_library']['flagged_true_failures'] + out['run3']['with_library']['flagged_true_failures']
print(f"failure rate among all dips (runs 2-3): {base_rate:.2f}; among flagged dips: {hits/fl:.2f}")
out['base_rate'] = base_rate; out['flag_hit_rate'] = hits/fl
json.dump(out, open('wave_chain.json', 'w'), indent=1)
