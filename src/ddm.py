"""Sequential-sampling (drift-diffusion / Wald SPRT) micro-foundation of a reasoning verifier.

V2 reasons by accumulating evidence X_t = s * mu * t + B_t (s = +1 if its evidence points to the
truth, s = -1 on a 'shared blind spot' where its evidence is misleading). Its log-odds are
L_t = L_0 + 2 mu X_t and it stops when |L_t| = A (a confidence target), so
   effort  = stopping time T  (~ reasoning tokens)
   verdict = sign of the barrier hit.
Showing V1's verdict d in {+1,-1} moves the starting log-odds to L_0 = gamma * d * l1, where
l1 = log(q/(1-q)) is V1's marginal reliability:
   gamma = 1      : calibrated Bayesian deference
   gamma > 1      : over-deference (sycophancy / anchoring)
   gamma = 0      : ignores the display
Shared blind spots: with probability c an item is a 'trap' on which V2's evidence is misleading
AND V1 is right only with probability q_trap (correlated errors).
Closed forms (Brownian motion with drift v, barriers 0 and Lb, start s0):
   P(hit Lb) = (1 - exp(-2 v s0)) / (1 - exp(-2 v Lb)),    E[T] = (Lb * P - s0) / v.
"""
import numpy as np


def bm_exit(v, a, x0):
    """drift v, barriers -a,+a, start x0 -> (P(hit +a), E[T])."""
    if x0 >= a:
        return 1.0, 0.0
    if x0 <= -a:
        return 0.0, 0.0
    s0, Lb = x0 + a, 2 * a
    if abs(v) < 1e-10:
        return s0 / Lb, s0 * (Lb - s0)
    P = (1 - np.exp(-2 * v * s0)) / (1 - np.exp(-2 * v * Lb))
    return P, (Lb * P - s0) / v


class DDMVerifier:
    def __init__(self, mu=1.0, A=3.0, c=0.15, q_clean=0.85, q_trap=0.3, gamma=1.0, bias=0.0):
        self.mu, self.A, self.c, self.qc, self.qt, self.g, self.bias = mu, A, c, q_clean, q_trap, gamma, bias

    @property
    def q(self):  # V1 marginal accuracy
        return (1 - self.c) * self.qc + self.c * self.qt

    def _run(self, s, L0):
        """evidence sign s (+1 toward truth); start log-odds L0 measured toward the TRUTH.
        returns (P correct, E[T])."""
        a = self.A / (2 * self.mu)
        x0 = (L0 + self.bias) / (2 * self.mu)
        return bm_exit(s * self.mu, a, x0)

    def outcomes(self):
        """Enumerate item types; returns dict with accuracy and expected effort for blind and shown,
        and the agreement-split effort statistics comparable to the experiment."""
        l1 = np.log(self.q / (1 - self.q))
        out = dict(blind_acc=0.0, blind_T=0.0, shown_acc=0.0, shown_T=0.0,
                   follow_wrong=0.0, follow_right=0.0, p_wrong_display=0.0, p_right_display=0.0,
                   T_agree=0.0, T_dis=0.0, Tb_agree=0.0, Tb_dis=0.0, w_agree=0.0, w_dis=0.0)
        for trap, pt in ((0, 1 - self.c), (1, self.c)):
            s = -1 if trap else 1
            pv1 = self.qt if trap else self.qc
            Pb, Tb = self._run(s, 0.0)
            out["blind_acc"] += pt * Pb; out["blind_T"] += pt * Tb
            for v1_right, pr in ((1, pv1), (0, 1 - pv1)):
                L0 = self.g * l1 * (1 if v1_right else -1)
                Ps, Ts = self._run(s, L0)
                w = pt * pr
                out["shown_acc"] += w * Ps; out["shown_T"] += w * Ts
                if v1_right:
                    out["follow_right"] += w * Ps; out["p_right_display"] += w
                else:
                    out["follow_wrong"] += w * (1 - Ps); out["p_wrong_display"] += w
                # agreement with V2's own (independent) blind run: blind verdict = display w.p.
                p_agree = Pb if v1_right else 1 - Pb
                out["T_agree"] += w * p_agree * Ts; out["w_agree"] += w * p_agree
                out["T_dis"] += w * (1 - p_agree) * Ts; out["w_dis"] += w * (1 - p_agree)
                out["Tb_agree"] += w * p_agree * Tb; out["Tb_dis"] += w * (1 - p_agree) * Tb
        out["follow_wrong"] /= max(out["p_wrong_display"], 1e-12)
        out["follow_right"] /= max(out["p_right_display"], 1e-12)
        out["ratio_agree"] = (out["T_agree"] / out["w_agree"]) / (out["Tb_agree"] / out["w_agree"])
        out["ratio_dis"] = (out["T_dis"] / out["w_dis"]) / (out["Tb_dis"] / out["w_dis"])
        out["v1_acc"] = self.q
        return out


def calibrated_gamma_conditional(m: DDMVerifier):
    """The deference that would be Bayes-correct if V2 knew errors are correlated: V1's reliability
    conditional on V2's own evidence differs by item type; a single gamma cannot match both, which is
    the correlation-neglect wedge. Returns the gamma that maximises shown accuracy (grid)."""
    gs = np.linspace(0, 3, 301)
    accs = []
    for g in gs:
        m2 = DDMVerifier(m.mu, m.A, m.c, m.qc, m.qt, g, m.bias)
        accs.append(m2.outcomes()["shown_acc"])
    return float(gs[int(np.argmax(accs))]), float(max(accs))
