"""
vegame.py -- The Visibility-Effort Verification Game (VEVG).

Players
  D        : designer (Stackelberg leader). Chooses disclosure probability rho in [0,1]
             (and, in extensions, the verifier order, the number of verifiers N and the
             reward weights alpha_i).
  V1, V2   : LLM verifiers (followers). Each chooses verification effort tau_i >= 0
             (= precision bought with test-time compute) at linear cost kappa_i * tau_i.

State / signals (Gaussian scoring core)
  Y        : latent quality of the candidate solution (flat prior; WLOG Y = 0)
  u ~ N(0,c)         : shared blind spot (error overlap) common to both LLMs; effort cannot remove it
  X_i = Y + u + e_i, e_i ~ N(0, 1/tau_i)   : verifier i's private evidence

Reports and aggregation
  V1 reports m1 = X1.
  With prob. rho V2 SEES m1 and reports  m2 = (1-w) X2 + w m1 + eta,  eta ~ N(0, nu)
       behavioural closure: w (anchoring weight) and nu (information destruction) are traits
       Bayes closure       : w = tau1/(tau1+tau2), nu = 0 (V2 combines optimally)
       pipeline output = m2 ("last reviewer decides")
  With prob. 1-rho V2 is BLIND, m2 = X2, and D aggregates optimally:
       output = (tau1 m1 + tau2 m2)/(tau1+tau2)                         (rule R_avg)

Payoffs
  U_i = -[ alpha_i * own-report MSE + (1-alpha_i) * pipeline MSE ] - kappa_i tau_i
        alpha_i = 1 : verifier graded on its own verdict (standard judge training / audits)
        alpha_i = 0 : verifier graded on the pipeline outcome (team reward, shared RL reward)
  W(rho) = pipeline MSE + lam * (kappa_1 tau_1 + kappa_2 tau_2)   (designer's loss)

Timing: D commits to rho -> V1,V2 choose efforts simultaneously knowing rho (ex-ante: before
the visibility coin is realised) -> signals, reports, output.
Solution concept: subgame-perfect (Stackelberg) equilibrium; followers play Nash.
"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq, minimize

EPS = 1e-9
TAU_MAX = 1e3


# ----------------------------------------------------------------------------------------
# Error variances (excess over the shared floor c is what effort can buy)
# ----------------------------------------------------------------------------------------
def var_visible(t1, t2, w, nu=0.0, c=0.0, closure="behavioral"):
    """MSE of V2's report when it sees m1."""
    t1 = max(t1, EPS); t2 = max(t2, EPS)
    if closure == "bayes":
        return c + 1.0 / (t1 + t2)
    return c + (1 - w) ** 2 / t2 + w ** 2 / t1 + nu


def var_blind_avg(t1, t2, c=0.0):
    """MSE of the designer's optimal (GLS) combination of two blind reports."""
    return c + 1.0 / max(t1 + t2, EPS)


def var_blind_last(t2, c=0.0):
    return c + 1.0 / max(t2, EPS)


# ----------------------------------------------------------------------------------------
# Player losses
# ----------------------------------------------------------------------------------------
class Params:
    def __init__(self, rho=0.5, w=0.5, nu=0.0, c=0.0, k1=1.0, k2=1.0, a1=1.0, a2=1.0,
                 lam=0.5, closure="behavioral", blind_rule="avg", theta=0.0, gexp=1.0):
        self.rho, self.w, self.nu, self.c = rho, w, nu, c
        self.gexp = gexp    # compute cost exponent: cost = kappa * tau**gexp (1 = linear, the baseline)
        self.theta = theta  # rationale 'focus gain': a shown rationale multiplies V2's precision per unit compute by (1+theta)
        self.k1, self.k2, self.a1, self.a2 = k1, k2, a1, a2
        self.lam, self.closure, self.blind_rule = lam, closure, blind_rule

    def copy(self, **kw):
        p = Params(**self.__dict__)
        for k, v in kw.items():
            setattr(p, k, v)
        return p


def pipeline_mse(t1, t2, p):
    vis = var_visible(t1, (1 + p.theta) * t2, p.w, p.nu, p.c, p.closure)
    blind = var_blind_avg(t1, t2, p.c) if p.blind_rule == "avg" else var_blind_last(t2, p.c)
    return p.rho * vis + (1 - p.rho) * blind


def own_mse(i, t1, t2, p):
    if i == 0:
        return p.c + 1.0 / max(t1, EPS)
    return p.rho * var_visible(t1, (1 + p.theta) * t2, p.w, p.nu, p.c, p.closure) + (1 - p.rho) * var_blind_last(t2, p.c)


def loss(i, t1, t2, p):
    a = p.a1 if i == 0 else p.a2
    k = p.k1 if i == 0 else p.k2
    ti = t1 if i == 0 else t2
    return a * own_mse(i, t1, t2, p) + (1 - a) * pipeline_mse(t1, t2, p) + k * ti ** p.gexp


def best_response(i, t_other, p):
    f = (lambda t: loss(0, t, t_other, p)) if i == 0 else (lambda t: loss(1, t_other, t, p))
    # losses are strictly convex in own effort -> bounded scalar minimisation on log scale
    g = lambda z: f(np.exp(z))
    r = minimize_scalar(g, bounds=(np.log(1e-6), np.log(TAU_MAX)), method="bounded",
                        options={"xatol": 1e-10})
    t = float(np.exp(r.x))
    return 0.0 if t < 1e-5 else t


def nash(p, t0=(1.0, 1.0), tol=1e-10, iters=500, return_path=False):
    """Gauss-Seidel best-response iteration (converges: unique NE, see Theorem 1)."""
    t1, t2 = t0
    path = [(t1, t2)]
    for _ in range(iters):
        n1 = best_response(0, t2, p)
        n2 = best_response(1, n1, p)
        path.append((n1, n2))
        if abs(n1 - t1) + abs(n2 - t2) < tol:
            t1, t2 = n1, n2
            break
        t1, t2 = n1, n2
    return (t1, t2, path) if return_path else (t1, t2)


def tau2_closed_form(rho, w, k2):
    """Theorem 2 (alpha=1, behavioural, ex-ante): tau2* = sqrt((1 - rho w (2-w))/k2)."""
    return np.sqrt((1 - rho * w * (2 - w)) / k2)


def welfare(t1, t2, p):
    return pipeline_mse(t1, t2, p) + p.lam * (p.k1 * t1 ** p.gexp + p.k2 * t2 ** p.gexp)


def eq_outcome(p):
    t1, t2 = nash(p)
    return dict(t1=t1, t2=t2, mse=pipeline_mse(t1, t2, p), compute=p.k1 * t1 ** p.gexp + p.k2 * t2 ** p.gexp,
                W=welfare(t1, t2, p))


def designer_opt(p, grid=201):
    rhos = np.linspace(0, 1, grid)
    Ws = np.array([eq_outcome(p.copy(rho=r))["W"] for r in rhos])
    j = int(np.argmin(Ws))
    lo, hi = rhos[max(j - 1, 0)], rhos[min(j + 1, grid - 1)]
    if hi > lo:
        r = minimize_scalar(lambda x: eq_outcome(p.copy(rho=x))["W"], bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-6})
        if r.fun < Ws[j]:
            return float(r.x), float(r.fun), rhos, Ws
    return float(rhos[j]), float(Ws[j]), rhos, Ws


def planner_opt(p):
    """Social planner chooses efforts (and rho) to minimise W directly (first-best)."""
    best = (np.inf, None)
    for rho in np.linspace(0, 1, 41):
        q = p.copy(rho=rho)
        f = lambda z: welfare(np.exp(z[0]), np.exp(z[1]), q)
        for z0 in ([0, 0], [1, -3], [-3, 1]):
            r = minimize(f, z0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000})
            if r.fun < best[0]:
                best = (r.fun, (rho, np.exp(r.x[0]), np.exp(r.x[1])))
    return best


# ----------------------------------------------------------------------------------------
# N-verifier sequential cascade with full visibility (rho = 1), own-report incentives
# ----------------------------------------------------------------------------------------
def cascade(N, w=0.5, kappa=1.0, c=0.0, nu=0.0, closure="behavioral", deanchor=False):
    """Returns efforts, final MSE and compute for an N-stage chain where stage k sees stage k-1.
    behavioural: m_k = (1-w) X_k + w m_{k-1} + eta;  V_k minimises its own report MSE + kappa tau_k.
    bayes      : V_k sees the posterior of stages <k (precision T_{k-1}) and best-responds.
    deanchor   : designer observes all reports, knows w and inverts the anchoring (nu = 0),
                 so it can use all private signals: MSE = c + 1/sum tau  (effort channel only)."""
    if closure == "bayes":
        taus, T = [], 0.0
        for k in range(N):
            t = max(0.0, 1 / np.sqrt(kappa) - T)
            taus.append(t); T += t
        return np.array(taus), c + 1 / T, kappa * T
    taus = [1 / np.sqrt(kappa)]
    v = 1 / taus[0]
    for k in range(1, N):
        t = (1 - w) / np.sqrt(kappa)           # FOC (1-w)^2/t^2 = kappa, independent of v_{k-1}
        taus.append(t)
        v = (1 - w) ** 2 / max(t, EPS) + w ** 2 * v + nu
    taus = np.array(taus)
    if deanchor:
        return taus, c + 1 / taus.sum(), kappa * taus.sum()
    return taus, c + v, kappa * taus.sum()


def cascade_blind(N, kappa=1.0, c=0.0):
    taus = np.full(N, 1 / np.sqrt(kappa))
    return taus, c + 1 / taus.sum(), kappa * taus.sum()


# ----------------------------------------------------------------------------------------
# Decomposition of the accuracy cost of visibility (Theorem 3)
# ----------------------------------------------------------------------------------------
def decomposition(p):
    """Splits MSE(rho) - MSE(0) into (i) misweighting, (ii) information destruction,
    (iii) effort (free-riding) channel."""
    t1b, t2b = nash(p.copy(rho=0.0))
    t1, t2 = nash(p)
    # fixed-effort cost of visibility at blind efforts
    wstar = t1b / (t1b + t2b)
    D = 1 / t1b + 1 / t2b
    w_eff = wstar if p.closure == "bayes" else p.w
    misweight = p.rho * (w_eff - wstar) ** 2 * D
    destruction = p.rho * (p.nu if p.closure != "bayes" else 0.0)
    total = pipeline_mse(t1, t2, p) - pipeline_mse(t1b, t2b, p.copy(rho=0.0))
    effort = total - misweight - destruction
    return dict(misweight=misweight, destruction=destruction, effort=effort, total=total)
