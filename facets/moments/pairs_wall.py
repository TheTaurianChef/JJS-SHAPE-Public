"""f(pairs, W): Jason Viera Sr.'s function (2026-12-14): "a function of a list of prime pairs (p, p') and the wall value W";
asked to return both (a) how many pairs sit at each gap and (b) each pair measured relative to the wall.
Link to the wall: zeros near height W resolve a prime pair (p, p') when |p' - p| <~ p'/W, and such a pair sits at
alpha = log p' / log W on Montgomery's scale (alpha > 1 = past the wall). Goldston-Montgomery: F(alpha) = 1 on [1, A]
is EQUIVALENT to the variance of primes in short intervals,
   V(h) = (1/X) sum_{x <= X} (theta(x+h) - theta(x) - h)^2 ~ h (log(X/h) - gamma0 - log 2 pi)   (Montgomery-Soundararajan,
from Hardy-Littlewood), with h = X/W, alpha = log X / log W. And V(h) is a weighted sum over ALL prime pairs with gap < h:
   sum_x (theta(x+h) - theta(x))^2 = sum_{p, p'} log p log p' (h - |p - p'|)_+.
So f returns (a) the gap table vs Hardy-Littlewood, (b) the pairs' positions relative to the wall and (c) the empirical
"F past the wall" ratio V / prediction. This is NUMERICAL EVIDENCE up to X, not a proof: it is what the primes look like
past the wall, not a theorem about all heights.   Usage: python3 pairs_wall.py   (writes pairs_wall.json)"""
import json, math, numpy as np
X = 30_000_000
GAMMA0, LOG2PI = 0.5772156649, math.log(2*math.pi)

def sieve(n):
    s = np.ones(n + 1, dtype=bool); s[:2] = False
    for i in range(2, int(n**0.5) + 1):
        if s[i]: s[i*i::i] = False
    return s

def pair_list(primes, isp, H):
    P, Q = [], []
    for h in range(2, H + 1, 2):
        m = primes[primes + h <= X]; m = m[isp[m + h]]
        P.append(m); Q.append(m + h)
    return np.concatenate(P).astype(np.int64), np.concatenate(Q).astype(np.int64)

def singular(h):
    s, n, p = 1.3203236316, h, 3          # 2 C2
    while n % 2 == 0: n //= 2
    while p*p <= n:
        if n % p == 0:
            s *= (p - 1)/(p - 2)
            while n % p == 0: n //= p
        p += 2
    if n > 2: s *= (n - 1)/(n - 2)
    return s

def f(pairs, W, primes):
    p, q = pairs; gaps = q - p
    # (a) gap table vs Hardy-Littlewood (count of p <= X - h with p + h prime ~ S(h) int_2^X dt/log^2 t)
    t = np.linspace(2, X, 2_000_001); li2 = np.trapezoid(1/np.log(t)**2, t)
    hs = np.arange(2, int(gaps.max()) + 1, 2); cnt = np.bincount(gaps, minlength=hs.max() + 1)[hs]
    hl = np.array([singular(int(h))*li2 for h in hs])
    # (b) positions relative to the wall: alpha = log p'/log W; "resolved" = gap <= p'/W; "past the wall" = alpha > 1
    alpha = np.log(q)/math.log(W); resolved = gaps <= q/W
    past = int(np.sum(resolved & (alpha > 1)))
    # (c) V(h) at h = X/W from the pair list (pairs with gap < h) + diagonal, minus the mean
    h = X/W
    lp, lq = np.log(p), np.log(q); m = gaps < h
    S = np.sum(np.log(primes)**2)*h + 2*np.sum((lp*lq*(h - gaps))[m])
    theta = np.sum(np.log(primes))
    V = S/X - 2*h*h*theta/X + h*h                   # (1/X) sum (theta(x+h)-theta(x))^2 - 2h mean + h^2 (boundary ~ h/X)
    pred = h*(math.log(X/h) - GAMMA0 - LOG2PI)
    return dict(W=W, h=h, alpha_of_X=math.log(X)/math.log(W), pairs_resolved_past_wall=past,
                V=V, V_pred=pred, ratio=V/pred, ratio_cramer=V/(h*math.log(X/h)),
                gap_table=[dict(h=int(a), count=int(b), hardy_littlewood=float(c), ratio=float(b/c))
                           for a, b, c in zip(hs, cnt, hl)])

if __name__ == "__main__":
    isp = sieve(X + 500); primes = np.nonzero(isp[:X + 1])[0].astype(np.int64)
    H = 240; pairs = pair_list(primes, isp, H)
    print(f"primes <= {X:,}: {len(primes):,}; pairs with gap <= {H}: {len(pairs[0]):,}", flush=True)
    out = []
    for h in (6, 12, 24, 50, 100, 200, 240):
        r = f(pairs, X/h, primes); out.append(r)
        print(f"  wall W = X/{h:<4d} = {X/h:>12,.0f}: X sits at alpha = {r['alpha_of_X']:.3f};"
              f" pairs resolved past the wall {r['pairs_resolved_past_wall']:>9,};"
              f" V/prediction = {r['ratio']:.3f} (vs plain random-model h log(X/h): {r['ratio_cramer']:.3f})", flush=True)
    g = out[0]['gap_table']
    print("  gap table (first 10 and some large):")
    for row in g[:10] + [r for r in g if r['h'] in (30, 60, 90, 120, 210, 240)]:
        print(f"    gap {row['h']:3d}: {row['count']:>8,} pairs, Hardy-Littlewood {row['hardy_littlewood']:>10,.0f}, ratio {row['ratio']:.3f}")
    rat = np.array([r['ratio'] for r in g]); print(f"  all {len(g)} gaps: HL ratio mean {rat.mean():.4f}, min {rat.min():.4f}, max {rat.max():.4f}")
    json.dump(out, open('pairs_wall.json', 'w'), indent=1)
