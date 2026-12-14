"""Why 2/3 is sticky: through the 3rd moment the zeros look exactly like "2/3 simple + 1/6 double zeros".
(Open idea from notes/NEXT-SESSION.md, 2026-12-14; the finding comes out of Jason Viera Sr.'s higher-moment programme.)

Long-run model, unfolded units, indicator window of width 1: the test kernel is kappa = K = sinc (K(x) = sin(pi x)/(pi x)),
whose Fourier transform is the indicator of [-1/2, 1/2], and the zeros follow the sine-kernel (GUE) correlations
R_n = det[K(x_i - x_j)]. m_k = lim tr G^k / N = (1/N) sum over all k-tuples (coincidences included) of the cyclic product
kappa(x_1 - x_2) kappa(x_2 - x_3) ... kappa(x_k - x_1).

EXACT VALUES (Fourier: K*K = K, K^2 has transform the triangle t(u) = (1 - |u|)_+, int K^4 = int t^2 = 2/3,
int int K(a)^2 K(b)^2 K(a-b)^2 = int t^3 = 1/2, int int K(a) K(b) K(a-b) = int 1_[-1/2,1/2]^3 = 1):
  m2 = 1 (same zero) + int K^2 (1 - K^2) = 1 + (1 - 2/3) = 4/3                              (Montgomery)
  m3 = 1 (all three the same)
     + 3 x int K^2 (1 - K^2) = 3 x 1/3 = 1                      (two the same, one different: 3 patterns)
     + int int K(a)K(b)K(a-b) det3 = 1 - 3 x 2/3 + 2 x 1/2 = 0   (all different; det3 = 1 - K(a)^2 - K(b)^2 - K(a-b)^2
                                                                  + 2 K(a) K(b) K(a-b))
     = 2  EXACTLY.
The adversary "2/3 of directions simple at eigenvalue 1, 1/6 double zeros at eigenvalue 2 (rest 0)" has moments
2/3 + 2/6 = 1, 2/3 + 4/6 = 4/3, 2/3 + 8/6 = 2, 2/3 + 16/6 = 10/3. Through the 3rd moment: identical.

CONSEQUENCE (rigorous, scalar/commuting model of lemma3.py, any cap on negative eigenvalues): for every admissible
degree-3 certificate (alpha, gamma, delta), i.e. with
   simple x >= 0:  alpha x + gamma x^2 + delta x^3 <= 1               (use x = 1)
   bad    y > 0 :  2 alpha - 2 alpha y - gamma y^2 - delta y^3 >= 0   (use y = 2: -2 alpha - 4 gamma - 8 delta >= 0)
the guaranteed share is
   alpha + (4/3) gamma + 2 delta = (2/3)(alpha + gamma + delta) - (1/6)(-2 alpha - 4 gamma - 8 delta) <= 2/3.
So no three-moment inequality of this shape can beat 2/3; Alpoge-Furman's degree-2 lemma (alpha, gamma, delta) = (2, -1, 0)
already reaches it. The 4th moment of the zeros (~3.22, sampled below) is below 10/3, which is why degree 4 can do better.

This script checks the exact values numerically (direct integrals in x) and re-samples m4 with more CUE matrices.
Usage: python3 third_moment_exact.py   (writes third_moment_exact.json)"""
import json, math, numpy as np
from longrun import kappa_fn, WINDOWS, moments, cue

def K(x): return np.sinc(x)                                   # numpy sinc(x) = sin(pi x)/(pi x)

def check_integrals():
    # 1-D: int K^2, int K^4 on a long grid (tails ~ 1/x^2 and 1/x^4; correct the K^2 tail analytically)
    L = 4000.0; x = np.linspace(-L, L, 8_000_001)
    i2 = np.trapezoid(K(x)**2, x) + 2*(1/(2*math.pi**2*L))   # tail of sin^2/(pi x)^2 averages 1/(2 pi^2 x^2)
    i4 = np.trapezoid(K(x)**4, x)
    # 2-D: the all-different 3-point term int int K(a)K(b)K(a-b) det3, on a grid (integrand decays fast in every direction)
    L2, n = 60.0, 2401; a = np.linspace(-L2, L2, n); A, B = np.meshgrid(a, a, indexing='ij')
    ka, kb, kc = K(A), K(B), K(A - B)
    det3 = 1 - ka**2 - kb**2 - kc**2 + 2*ka*kb*kc
    f = ka*kb*kc
    t_cyc = np.trapezoid(np.trapezoid(f, a), a)                # -> 1
    t_all = np.trapezoid(np.trapezoid(f*det3, a), a)          # -> 0
    t_sq = np.trapezoid(np.trapezoid((ka*kb*kc)**2, a), a)    # -> 1/2
    return dict(int_K2=i2, int_K4=i4, int3_cyclic=t_cyc, int3_K2K2K2=t_sq, int3_all_different=t_all,
                m2=1 + (i2 - i4), m3=1 + 3*(i2 - i4) + t_all)

def resample(samples=24, n=1500, seed=7):
    rng = np.random.default_rng(seed); kap = kappa_fn(WINDOWS['indicator']); ms = []
    for i in range(samples):
        m, _ = moments(cue(n, rng), kap, period=float(n)); ms.append(m)
        print(f"  CUE sample {i+1}/{samples}: m2 {m[1]:.4f} m3 {m[2]:.4f} m4 {m[3]:.4f}", flush=True)
    ms = np.array(ms); return ms.mean(0).tolist(), (ms.std(0, ddof=1)/math.sqrt(len(ms))).tolist()

def dual_check():
    # the bound alpha + (4/3) gamma + 2 delta written as the adversary's average, for a few admissible certificates
    out = []
    for al, ga, de in ((2.0, -1.0, 0.0), (1.990824863353124, -0.9862419574868024, -0.004582905866321596)):
        val = al + 4/3*ga + 2*de; dual = 2/3*(al + ga + de) - 1/6*(-2*al - 4*ga - 8*de)
        out.append(dict(certificate=[al, ga, de], value=val, dual_form=dual, simple_at_1=al + ga + de,
                        double_at_2=-2*al - 4*ga - 8*de))
    return out

if __name__ == "__main__":
    ex = check_integrals()
    print("exact-value checks (expected: int K^2 = 1, int K^4 = 2/3, cyclic = 1, K^2K^2K^2 = 1/2, all-different = 0,"
          " m2 = 4/3, m3 = 2):")
    for k, v in ex.items(): print(f"  {k:20s} {v:.6f}")
    print("dual form of the degree-3 bound (adversary average; must be <= 2/3):")
    du = dual_check()
    for d in du: print(f"  certificate {np.round(d['certificate'], 4).tolist()}: bound {d['value']:.4f} = "
                       f"(2/3) x {d['simple_at_1']:.4f} - (1/6) x {d['double_at_2']:.4f}")
    print("re-sampling the long-run moments (CUE, 24 x 1,500):")
    mean, se = resample()
    print(f"  m2 {mean[1]:.4f} +- {se[1]:.4f} (exact 4/3), m3 {mean[2]:.4f} +- {se[2]:.4f} (exact 2), "
          f"m4 {mean[3]:.4f} +- {se[3]:.4f} (adversary 10/3 = 3.3333)")
    json.dump(dict(exact_checks=ex, dual=du, resampled_mean=mean, resampled_se=se,
                   adversary=dict(weights={'0': 1/6, '1': 2/3, '2': 1/6}, moments=[1, 4/3, 2, 10/3])),
              open('third_moment_exact.json', 'w'), indent=1)
