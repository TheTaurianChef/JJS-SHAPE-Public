"""Open idea from notes/NEXT-SESSION.md: prove (or refute) m3 = 3 m2 - 2 for windows of width w >= 1.
(Follows Jason Viera Sr.'s higher-moment programme; third_moment_exact.py did w = 1.)

Long-run model as in bandwidth.py: kernel kappa(x) = sinc(w x) (transform (1/w) 1[|u| <= w/2]), zeros with sine-kernel
correlations, K = sinc (transform 1[|u| <= 1/2]). Splitting the k-tuples by coincidences:
   m2 = 1 + I,   m3 = 1 + 3 I + T,   I = int kappa^2 (1 - K^2),
   T  = int int kappa(a) kappa(b) kappa(a-b) det3(a, b)   (all three zeros different).
So m3 - (3 m2 - 2) = T EXACTLY, and the question is whether T = 0.

THEOREM (this model):  T = (1 - w)_+^3 / w^2.  So m3 = 3 m2 - 2 for every w >= 1 and m3 > 3 m2 - 2 for w < 1.
Proof (Fourier; for even f, g, h: int int f(a) g(b) h(a-b) = int f^ g^ h^):
  det3 = 1 - K(a)^2 - K(b)^2 - K(a-b)^2 + 2 K(a) K(b) K(a-b), three pieces:
  (i)   int kappa^3-term          = int (kappa^)^3                        = 1/w^2
  (ii)  -3 int (kappa K^2)^ (kappa^)^2 = -(3/w^3) int int_{|t|,|s|<=w/2} tri(t-s)
        tri = (1-|v|)_+; int tri(v) (w - |v|)_+ dv = w - 1/3 (w >= 1),  w^2 - w^3/3 (w < 1)
                                  -> -(3w - 1)/w^3 (w >= 1),  1 - 3/w (w < 1)
  (iii) +2 int ((kappa K)^)^3, (kappa K)^ = trapezoid: height 1/w on |t| <= (w-1)/2, ramps of width 1  (w >= 1)
                                  -> 2 (w - 1/2)/w^3 = (2w - 1)/w^3 (w >= 1),  2 - w (w < 1)
  Sum, w >= 1: [w - (3w - 1) + (2w - 1)]/w^3 = 0.   Sum, w < 1: 1/w^2 - 3/w + 3 - w = (1 - w)^3/w^2.   QED
Same pieces give m2 = 1 + 1/(3 w^2) (w >= 1), 1/w + w/3 (w < 1), matching bandwidth.py.

CONSEQUENCE: for every w >= 1 the moments 1, m2, m3 are EXACTLY those of the adversary
"p1 = 2 - m2 simple (eigenvalue 1), p2 = (m2 - 1)/2 double zeros (eigenvalue 2), rest 0", and the dual argument of
third_moment_exact.py goes through verbatim (adversary at x = 1 and y = 2): no degree-3 certificate beats 2 - m2, which
the degree-2 lemma (2, -1, 0) already reaches. This turns bandwidth.py finding (2) ("3rd moment adds nothing at any B")
from a sampled observation into a statement proved in the model.

This script checks T by direct 2-D integration.  Usage: python3 m3_identity.py   (writes m3_identity.json)"""
import json, numpy as np

def T_numeric(w, L=60.0, n=2401):
    a = np.linspace(-L, L, n); A, B = np.meshgrid(a, a, indexing='ij')
    ka, kb, kc = np.sinc(A), np.sinc(B), np.sinc(A - B)
    det3 = 1 - ka**2 - kb**2 - kc**2 + 2*ka*kb*kc
    f = np.sinc(w*A)*np.sinc(w*B)*np.sinc(w*(A - B))*det3
    return float(np.trapezoid(np.trapezoid(f, a), a))

def T_exact(w): return max(1 - w, 0.0)**3/w**2

if __name__ == "__main__":
    rows = []
    print(" w      T numeric    T exact (1-w)_+^3/w^2")
    for w in (0.5, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0):
        tn, te = T_numeric(w), T_exact(w); rows.append(dict(w=w, T_numeric=tn, T_exact=te))
        print(f" {w:4.2f}  {tn:11.6f}  {te:11.6f}", flush=True)
    json.dump(rows, open('m3_identity.json', 'w'), indent=1)
