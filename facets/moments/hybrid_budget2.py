"""Hybrid budget, full pair model (follows hybrid_budget.py; 2026-12-14, Jason Viera Sr.).
A share eps of zeros off the line at offset v, in pairs rho, 1 - conj rho at one height. Per zero (normalised, density 1):
  share >= 2 - C(A) - cost,  cost = eps (1 - R(2v)) + 2 eps (1 - eps) D(v) + eps^2 D(2v) / 2
  R(2v) = the pair's own cross term (shift 2v, u = 0); D(v) = negative mass of Re r(u - iv) over u (both signs);
  on/off pairs at shift v; off/off pairs at different heights: half at shift 0 (harmless), half at shift 2v.
Reports, for each v, the largest eps (up to 1/3, the most that can be off the line given the 0.6725 theorem... used
only as a cap) keeping the share above the record 0.67353.  Usage: python3 hybrid_budget2.py"""
import json, numpy as np
from complex_shift import optimum, re_r
RECORD = 0.67353
us = np.linspace(0, 12, 2401); du = us[1]-us[0]
vs = [0.05, 0.1, 0.159, 0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5]
def D(al, wa, rhat, r0, v):
    vals = np.array([re_r(al, wa, rhat, u, v) for u in us])/r0
    return -2*np.sum(np.minimum(vals, 0))*du
out = []
for A in (1.5, 2.0):
    share, al, wa, rhat = optimum(A); r0 = re_r(al, wa, rhat, 0, 0)
    print(f"A = {A}: share {share:.5f}, margin over record {share-RECORD:+.5f}", flush=True)
    rows = []
    for v in vs:
        Dv, D2 = D(al, wa, rhat, r0, v), D(al, wa, rhat, r0, 2*v); R2 = re_r(al, wa, rhat, 0, 2*v)/r0
        cost = lambda e: e*(1 - R2) + 2*e*(1-e)*Dv + e*e*D2/2
        es = np.linspace(0, 1/3, 3334)
        ok = [e for e in es if share - cost(e) >= RECORD]
        # largest eps such that all smaller eps are fine
        emax = 0.0
        for e in es:
            if share - cost(e) >= RECORD: emax = e
            else: break
        worst = min(share - cost(e) for e in es)
        rows.append(dict(v=v, D=Dv, D2v=D2, R2v=R2, eps_max=float(emax), worst_share=float(worst)))
        print(f"   v = {v:5.3f}: D(v) {Dv:9.3g}  D(2v) {D2:9.3g}  R(2v) {R2:10.3g}  -> eps allowed up to {emax:.4g}"
              f"{'  (all eps up to 1/3 fine)' if emax >= 1/3-1e-4 else ''}", flush=True)
    out.append(dict(A=A, share=share, rows=rows))
json.dump(out, open('hybrid_budget2.json','w'), indent=1)
