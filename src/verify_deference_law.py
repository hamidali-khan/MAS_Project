"""Certificate for the DEFERENCE LAW (Bayes closure, alpha = 1, verdict always shown, ex-ante timing).

V2 treats the shown verdict as a signal of precision tau1 and buys its own precision tau2 at cost kappa2 per unit.
Its loss is 1/(tau1 + tau2) + kappa2 * tau2, so
    tau2* = max(0, 1/sqrt(kappa2) - tau1)            (own checking effort)
    w*    = tau1 / (tau1 + tau2*) = min(1, tau1 * sqrt(kappa2))   (weight on the shown verdict)
In the two-verifier game V1 is itself blind, so tau1 = 1/sqrt(kappa1) and w* = min(1, sqrt(kappa2/kappa1)):
a rational second verifier stops checking entirely (pure rubber stamp) once its checking costs as much as the
first verifier's, and below that its deference grows with the square root of its relative checking cost.
Empirical counterpart: deference of a non-reasoning verifier rises steeply with solution length (results/trap.md).
Writes results/theory_checks_deference.txt."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from vegame import Params, nash

ROOT = os.path.join(os.path.dirname(__file__), "..")
lines, mx = [], 0.0
for k1 in (0.25, 0.5, 1.0, 2.0, 4.0):
    for k2 in (0.02, 0.05, 0.2, 0.5, 1.0, 1.5, 3.0, 8.0):
        for c in (0.0, 0.3, 1.0):
            p = Params(rho=1.0, w=0.5, nu=0.0, c=c, k1=k1, k2=k2, a1=1.0, a2=1.0, lam=0.5, closure="bayes", blind_rule="avg")
            t1, t2 = nash(p)
            w = t1 / (t1 + t2)
            err = max(abs(t1 - 1 / np.sqrt(k1)), abs(t2 - max(0.0, 1 / np.sqrt(k2) - 1 / np.sqrt(k1))), abs(w - min(1.0, np.sqrt(k2 / k1))))
            mx = max(mx, err)
lines.append(f"Deference law (Bayes closure): tau1*=1/sqrt(k1), tau2*=max(0,1/sqrt(k2)-1/sqrt(k1)), w*=min(1,sqrt(k2/k1))")
lines.append(f"  grid: 5 x 8 x 3 = 120 (k1, k2, c) points; max abs error vs closed form = {mx:.2e}  -> {'PASS' if mx < 1e-6 else 'FAIL'}")
lines.append("  shared blind spot c does not enter (additive floor); rubber-stamping (tau2*=0, w*=1) iff k2 >= k1")
open(os.path.join(ROOT, "results", "theory_checks_deference.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
