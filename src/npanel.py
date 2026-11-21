"""N-verifier panel game: the N-player extension of the visibility-effort game (20 Nov 2026).

N verifiers check the same item in parallel and blind (no one sees another's verdict); the designer pools their
reports optimally (precision-weighted). Verifier i chooses effort tau_i (precision bought with reasoning compute) at
cost kappa_i * tau_i and minimises
    L_i = alpha_i * (own error) + (1 - alpha_i) * (panel error) + kappa_i * tau_i,
    own error = c + 1/tau_i,   panel error = c + 1/T,   T = tau_1 + ... + tau_N,
where c is the shared blind spot (a constant here: effort cannot remove it). alpha_i = 1 is own-verdict grading,
alpha_i = 0 a team reward. Through T, every verifier's loss depends on every other verifier's effort, so this is a
genuine N-player game. The designer (leader) chooses the panel size N and the grading weights alpha.

Results, each certified numerically below:
  P1 For every N it is a weighted potential game, Phi = sum_i (alpha_i/tau_i + kappa_i tau_i)/(1 - alpha_i) + 1/T
     (all alpha_i < 1); the equilibrium is unique and equals argmin Phi. A verifier with alpha_i = 1 has a dominant
     strategy. Best-response dynamics and independent policy-gradient learners converge to it.
  P2 Efforts are strategic substitutes: a verifier's best effort falls as the others' total effort S rises, with
     slope in (-1, 0]. Under a team reward the slope is exactly -1: every unit of the others' effort displaces one
     unit of its own.
  P3 Equal costs and grading: total effort T* = sqrt(N^2 alpha + 1 - alpha) / sqrt(kappa).
     Team reward: T* = 1/sqrt(kappa) for EVERY N (the panel checks no more than one verifier alone).
     Own grading: T* = N/sqrt(kappa) (duplicated effort).
  P4 Unequal costs, team reward: only the cheapest verifier works; everyone else free-rides completely.
  P5 Design: first best is T_FB = 1/sqrt(lambda * kappa_min) (lambda = designer's compute price relative to error).
     With equal costs the grading weight alpha* = (1/lambda - 1)/(N^2 - 1) implements it for 1/N^2 <= lambda <= 1.
  C1 Visible chain (stage k sees stage k-1, sequential, subgame-perfect equilibrium by exact backward induction):
     with equal costs and ANY gradings, stage k < N tops up only to its private target sqrt(alpha_k/kappa), because
     it anticipates that the last stage tops the pipeline up; the last stage tops up to 1/sqrt(kappa). Total checking
     is one verifier's worth for every N. Visibility therefore removes the panel's scaling in N (P3).
  The designer (Stackelberg leader) chooses the structure (blind panel or visible chain), N and alpha; for
  lambda < 1 a blind panel with alpha* reaches first best and no visible chain of any length can.

Usage: python npanel.py [seeds]   -> results/npanel.json, results/npanel.md, results/npanel_log.txt, figures/F15_npanel.png
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import brentq, minimize

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R, F = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")


# ---------------------------------------------------------------------------------------------- the game
def loss(i, t, a, k, c=0.0):
    T = t.sum()
    return a[i] * (c + 1 / t[i]) + (1 - a[i]) * (c + 1 / T) + k[i] * t[i]


def potential(t, a, k):
    return sum((a[i] / t[i] + k[i] * t[i]) / (1 - a[i]) for i in range(len(t))) + 1 / t.sum()


def best_response(ai, ki, S):
    """argmin over tau >= 0 of ai/tau + (1-ai)/(tau+S) + ki*tau, given the others' total effort S."""
    if ai <= 0:
        return max(0.0, 1 / np.sqrt(ki) - S)
    g = lambda x: ai / x ** 2 + (1 - ai) / (x + S) ** 2 - ki          # strictly decreasing first-order condition
    return brentq(g, 1e-12, 1e6, xtol=1e-14, rtol=1e-14)


def br_slope(ai, ki, S):
    """d tau_i / d S at the best response (implicit function theorem); lies in (-1, 0]."""
    x = best_response(ai, ki, S)
    if ai <= 0:
        return -1.0 if x > 0 else 0.0
    A, B = ai / x ** 3, (1 - ai) / (x + S) ** 3
    return -B / (A + B)


def nash(a, k, tol=1e-13, iters=100000):
    """Gauss-Seidel best-response dynamics (converge in potential games). Returns efforts and sweeps used."""
    a, k = np.asarray(a, float), np.asarray(k, float)
    t = np.full(len(a), 0.5)
    for it in range(iters):
        old = t.copy()
        for i in range(len(a)):
            t[i] = best_response(a[i], k[i], t.sum() - t[i])
        if np.abs(t - old).max() < tol:
            return t, it + 1
    return t, iters


def total_closed_form(N, alpha, kappa=1.0):
    return np.sqrt(N ** 2 * alpha + 1 - alpha) / np.sqrt(kappa)


def alpha_star(N, lam):
    return (1 / lam - 1) / (N ** 2 - 1)


# ---------------------------------------------------------------------------------------------- visible chain
# Stage k sees stage k-1's report and moves after it (sequential game, Bayes closure: a report carries the accumulated
# precision S_{k-1} = tau_1 + ... + tau_{k-1}). Stage k's own error is c + 1/S_k, the pipeline output is the last report
# (error c + 1/S_N). L_k = alpha_k/S_k + (1 - alpha_k)/S_N + kappa_k tau_k. Solution concept: subgame-perfect equilibrium.
# Theorem (equal costs, any gradings alpha_k in [0, 1]): stage k < N tops up to its PRIVATE target sqrt(alpha_k/kappa)
# (it anticipates that the last stage will top the pipeline up anyway, so the pipeline part of its reward gives it no
# incentive); the last stage tops up to 1/sqrt(kappa). Total checking = 1/sqrt(kappa) for every N and every grading.
def chain_closed(a, kappa=1.0):
    S, t = 0.0, []
    for j, aj in enumerate(a):
        target = 1 / np.sqrt(kappa) if j == len(a) - 1 else np.sqrt(aj / kappa)
        t.append(max(0.0, target - S)); S += t[-1]
    return np.array(t)


def chain_spe(a, k, G=200001, Smax=6.0):
    """Exact backward induction on a fine precision grid (no functional form assumed). For each stage, the policy maps
    the inherited precision s to the chosen S_k >= s minimising alpha_k/S_k + (1-alpha_k)/Phi_{k+1}(S_k) + kappa_k S_k,
    where Phi_{k+1} is the final precision the successors' equilibrium policies produce. A suffix-argmin gives every
    s at once. Returns the on-path efforts."""
    S = np.linspace(1e-4, Smax, G)
    phi_next = S.copy()                      # after the last stage, final precision = S_N
    pol = []
    for j in reversed(range(len(a))):
        f = a[j] / S + (1 - a[j]) / phi_next + k[j] * S
        idx = np.empty(G, int); best = G - 1
        for i in range(G - 1, -1, -1):       # suffix argmin (ties -> smallest S, i.e. least effort)
            if f[i] <= f[best]:
                best = i
            idx[i] = best
        pol.append(idx); phi_next = phi_next[idx]
    pol = pol[::-1]
    i, prev, t = 0, 0.0, []
    for j in range(len(a)):
        i = pol[j][i]; t.append(S[i] - prev); prev = S[i]
    t[0] = S[pol[0][0]]                      # stage 1 starts from zero precision
    return np.array(t)


def marl_chain(alpha, kappa, c=0.3, iters=3000, batch=4096, seed=0, sig0=0.35, sig1=0.08, lr=0.03,
               tau_min=1e-3, tau_max=20.0):
    """Independent REINFORCE learners in the SEQUENTIAL chain. Stage k observes the precision of the report it is shown
    and checks until its own precision reaches a target it learns ("check until confident enough"): tau_k =
    max(0, target_k - S_{k-1}). This policy class contains the subgame-perfect strategies. Episodes: u ~ N(0, c),
    stage k's signal X_k = u + e_k/sqrt(tau_k), its report is the Bayes update of the shown report, the pipeline output
    is the last report; r_k = -[alpha_k m_k^2 + (1 - alpha_k) m_N^2] - kappa_k tau_k."""
    rng = np.random.default_rng(seed)
    a, k = np.asarray(alpha, float), np.asarray(kappa, float)
    N = len(a)
    mu, m1, v1 = np.zeros(N), np.zeros(N), np.zeros(N)
    hist = []
    for it in range(iters):
        sig = sig0 + (sig1 - sig0) * it / iters
        z = mu + sig * rng.standard_normal((batch, N))
        target = np.clip(np.exp(z), tau_min, tau_max)
        u = rng.normal(0, np.sqrt(c), batch)
        S = np.zeros(batch); m = np.zeros(batch); reps, taus = [], []
        for j in range(N):
            tau = np.maximum(0.0, target[:, j] - S)
            x = u + rng.standard_normal(batch) / np.sqrt(np.maximum(tau, 1e-12))
            Sn = S + tau
            m = np.where(tau > 0, (S * m + tau * x) / np.maximum(Sn, 1e-12), m)
            S = Sn; reps.append(m); taus.append(tau)
        reps, taus = np.array(reps).T, np.array(taus).T
        r = -(a * reps ** 2 + (1 - a) * reps[:, -1:] ** 2) - k * taus
        g = np.mean((r - r.mean(0)) * (z - mu) / sig ** 2, axis=0)
        m1 = 0.9 * m1 + 0.1 * g
        v1 = 0.999 * v1 + 0.001 * g * g
        mu = mu + lr * (m1 / (1 - 0.9 ** (it + 1))) / (np.sqrt(v1 / (1 - 0.999 ** (it + 1))) + 1e-8)
        mu = np.clip(mu, np.log(tau_min), np.log(tau_max))
        if it % 10 == 0:
            hist.append(np.exp(mu))
    tgt = np.array(hist)[-30:].mean(0)
    S, t = 0.0, []
    for j in range(N):                       # on-path efforts implied by the learned targets
        t.append(max(0.0, tgt[j] - S)); S += t[-1]
    return np.array(t), tgt


# ---------------------------------------------------------------------------------------------- learning
def marl_panel(alpha, kappa, c=0.3, iters=3000, batch=4096, seed=0, sig0=0.35, sig1=0.08, lr=0.03,
               tau_min=1e-3, tau_max=20.0):
    """Independent REINFORCE learners, one Gaussian policy over log-effort each. They see only SAMPLED rewards of
    simulated verification episodes: u ~ N(0, c) shared blind spot, X_i = u + e_i/sqrt(tau_i), panel output = the
    precision-weighted average, reward r_i = -[alpha_i X_i^2 + (1 - alpha_i) out^2] - kappa_i tau_i.
    No agent knows the game, the others' rewards or the others' efforts."""
    rng = np.random.default_rng(seed)
    a, k = np.asarray(alpha, float), np.asarray(kappa, float)
    N = len(a)
    mu, m, v = np.zeros(N), np.zeros(N), np.zeros(N)
    hist = []
    for it in range(iters):
        sig = sig0 + (sig1 - sig0) * it / iters
        z = mu + sig * rng.standard_normal((batch, N))
        t = np.clip(np.exp(z), tau_min, tau_max)
        u = rng.normal(0, np.sqrt(c), batch)
        x = u[:, None] + rng.standard_normal((batch, N)) / np.sqrt(t)
        out = (t * x).sum(1) / t.sum(1)
        r = -(a * x ** 2 + (1 - a) * out[:, None] ** 2) - k * t
        g = np.mean((r - r.mean(0)) * (z - mu) / sig ** 2, axis=0)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mu = mu + lr * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-8)
        mu = np.clip(mu, np.log(tau_min), np.log(tau_max))
        if it % 10 == 0:
            hist.append(np.exp(mu))
    hist = np.array(hist)
    return hist[-30:].mean(0), hist          # final efforts = mean over the last 300 iterations


# ---------------------------------------------------------------------------------------------- certificates
def certify(log):
    rng = np.random.default_rng(0)
    cert = {}
    # P1 potential identity, NE = argmin Phi, uniqueness from random starts, N = 2..8, heterogeneous alpha/kappa
    e_id = e_arg = e_uni = 0.0; sweeps = []
    for _ in range(300):
        N = int(rng.integers(2, 9)); a = rng.uniform(0.02, 0.98, N); k = rng.uniform(0.3, 3, N)
        t = rng.uniform(0.05, 3, N); i = int(rng.integers(N)); t2 = t.copy(); t2[i] = rng.uniform(0.05, 3)
        e_id = max(e_id, abs((loss(i, t2, a, k) - loss(i, t, a, k)) - (1 - a[i]) * (potential(t2, a, k) - potential(t, a, k))))
        ne, sw = nash(a, k); sweeps.append(sw)
        am = minimize(lambda y: potential(np.exp(y), a, k), np.log(ne) + rng.normal(0, .5, N), method="BFGS",
                      options={"gtol": 1e-12}).x
        e_arg = max(e_arg, np.abs(ne - np.exp(am)).max())
        for _ in range(3):   # BR dynamics from random starts reach the same point
            t0 = rng.uniform(0.01, 5, N); tt = t0.copy()
            for _ in range(5000):
                old = tt.copy()
                for j in range(N):
                    tt[j] = best_response(a[j], k[j], tt.sum() - tt[j])
                if np.abs(tt - old).max() < 1e-13:
                    break
            e_uni = max(e_uni, np.abs(tt - ne).max())
    cert["P1_potential_identity_max_err"] = e_id
    cert["P1_NE_minus_argmin_Phi_max"] = e_arg
    cert["P1_NE_from_random_starts_max_gap"] = e_uni
    cert["P1_BR_sweeps_median_max"] = [int(np.median(sweeps)), int(max(sweeps))]
    log(f"[P1] potential identity max error {e_id:.1e}; |NE - argmin Phi| <= {e_arg:.1e}; "
        f"BR dynamics from 900 random starts reach the same NE (max gap {e_uni:.1e}); sweeps median {np.median(sweeps):.0f}")
    # dominant strategy when alpha_i = 1
    d = max(abs(best_response(1.0, kk, S) - 1 / np.sqrt(kk)) for kk in (0.5, 1, 2) for S in (0, .5, 2, 10))
    cert["P1_dominant_alpha1_max_err"] = d
    log(f"[P1] alpha_i = 1: best response 1/sqrt(kappa_i) whatever the others do (max error {d:.1e})")
    # P2 strategic substitutes
    sl = [br_slope(aa, kk, S) for aa in np.linspace(0.01, 0.99, 25) for kk in (0.5, 1, 2) for S in np.linspace(0, 4, 21)]
    num = []
    for aa in (0.1, 0.5, 0.9):
        for S in (0.2, 1.0, 3.0):
            h = 1e-6; num.append(abs((best_response(aa, 1, S + h) - best_response(aa, 1, S - h)) / (2 * h) - br_slope(aa, 1, S)))
    cert["P2_slope_range"] = [float(min(sl)), float(max(sl))]
    cert["P2_slope_formula_vs_numeric_max_err"] = float(max(num))
    cert["P2_team_reward_slope"] = br_slope(0.0, 1.0, 0.3)
    log(f"[P2] best-response slope in [{min(sl):.3f}, {max(sl):.3f}] (strategic substitutes); formula vs finite "
        f"difference {max(num):.1e}; team reward slope = {br_slope(0.0, 1.0, 0.3):.0f} (one-for-one crowd-out)")
    # P3 closed form, symmetric
    e3 = 0.0
    for N in range(1, 11):
        for aa in (0.0, 0.05, 0.25, 0.5, 0.75, 1.0):
            for kk in (0.5, 1.0, 2.0):
                ne, _ = nash(np.full(N, aa), np.full(N, kk))
                e3 = max(e3, abs(ne.sum() - total_closed_form(N, aa, kk)))
    cert["P3_closed_form_max_err"] = e3
    log(f"[P3] total effort sqrt(N^2 a + 1 - a)/sqrt(kappa): max error {e3:.1e} over N = 1..10, 6 gradings, 3 costs")
    # P4 unequal costs, team reward
    e4 = 0.0
    for _ in range(200):
        N = int(rng.integers(2, 9)); k = rng.uniform(0.3, 3, N)
        ne, _ = nash(np.zeros(N), k); j = int(np.argmin(k))
        e4 = max(e4, abs(ne[j] - 1 / np.sqrt(k[j])), np.abs(np.delete(ne, j)).max())
    cert["P4_team_reward_only_cheapest_max_err"] = e4
    log(f"[P4] team reward, unequal costs: only the cheapest verifier works (max error {e4:.1e}, 200 random panels)")
    # P5 design: grading weight implements first best
    e5 = 0.0; rows = []
    for N in (2, 3, 5, 8):
        for lam in (0.25, 0.5, 0.8, 1.0):
            if lam < 1 / N ** 2:
                continue
            as_ = alpha_star(N, lam); ne, _ = nash(np.full(N, as_), np.ones(N))
            e5 = max(e5, abs(ne.sum() - 1 / np.sqrt(lam))); rows.append((N, lam, as_))
    cert["P5_alpha_star_max_err"] = e5
    log(f"[P5] grading weight alpha* = (1/lambda - 1)/(N^2 - 1) reaches first-best total effort (max error {e5:.1e})")
    # C1 visible chain, equal costs, random gradings: backward induction = closed form, total = 1/sqrt(kappa)
    ec = et = 0.0
    for _ in range(40):
        N = int(rng.integers(2, 7)); a = rng.uniform(0, 1, N); a[rng.random(N) < .2] = 0.0; kk = float(rng.choice([.5, 1., 2.]))
        dp = chain_spe(a, np.full(N, kk), G=120001, Smax=3 / np.sqrt(kk))
        ec = max(ec, np.abs(dp - chain_closed(a, kk)).max()); et = max(et, abs(dp.sum() - 1 / np.sqrt(kk)))
    cert["C1_chain_backward_induction_vs_closed_form_max_err"] = ec
    cert["C1_chain_total_minus_one_verifier_max_err"] = et
    log(f"[C1] visible chain, equal costs, 40 random gradings and N = 2..6: exact backward induction matches the closed "
        f"form (max error {ec:.1e}, grid resolution); total checking = one verifier's for every N (max error {et:.1e})")
    # cross-check against the published own-grading chain theorem (Thm 8(iii)), unequal costs
    e8 = 0.0
    for _ in range(20):
        N = int(rng.integers(2, 7)); k = rng.uniform(0.3, 3, N)
        S, ref = 0.0, []
        for kk in k:
            ref.append(max(0.0, 1 / np.sqrt(kk) - S)); S += ref[-1]
        e8 = max(e8, np.abs(chain_spe(np.ones(N), k, G=120001, Smax=2.5) - np.array(ref)).max())
    cert["C1_matches_theorem8iii_max_err"] = e8
    log(f"[C1] own grading, unequal costs: backward induction reproduces Theorem 8(iii) (max error {e8:.1e})")
    return cert


def efficiency_table(c=0.3, lam=1.0):
    """Equal costs (kappa = 1): total effort, panel error, compute vs first best, PoA = W_NE / W_FB."""
    out = []
    TFB = 1 / np.sqrt(lam); WFB = c + 1 / TFB + lam * TFB
    for N in (1, 2, 3, 5, 8):
        for lab, aa in (("team reward", 0.0), ("mixed (0.25)", 0.25), ("own verdict", 1.0)):
            T = total_closed_form(N, aa)
            W = c + 1 / T + lam * T
            out.append(dict(N=N, grading=lab, alpha=aa, total_effort=T, panel_error=c + 1 / T, compute_vs_FB=T / TFB, PoA=W / WFB))
    return out


def make_figure(rl, seeds):
    from style import plt, C, INK2, label_end
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1, 1.25]})
    S = np.linspace(0, 3, 200)
    grades = (("team reward", 0.0, C[0]), ("mixed grading (α = 0.25)", 0.25, C[1]), ("own-verdict grading", 1.0, C[2]))
    for lab, aa, col in grades:
        ax[0].plot(S, [best_response(aa, 1.0, s) for s in S], color=col, label=lab)
    ax[0].set_xlabel("other verifiers' total effort")
    ax[0].set_ylabel("this verifier's best effort")
    ax[0].set_title("(a) Best effort falls as the others work more", loc="left")
    ax[0].set_ylim(0, 1.15); ax[0].legend(fontsize=8.5, loc="upper right")
    Ns = np.arange(1, 9)
    short = {0.0: "panel, team reward", 0.25: "panel, mixed grading", 1.0: "panel, own-verdict grading"}
    for lab, aa, col in grades:
        ax[1].plot(Ns, total_closed_form(Ns, aa), color=col)
        pts = [r for r in rl if r["case"] == "equal costs" and r["alpha"] == aa]
        ax[1].errorbar([r["N"] - 0.1 for r in pts], [r["learned_total_mean"] for r in pts], yerr=[r["learned_total_sd"] for r in pts],
                       fmt="o", ms=6, color=col, mec="white", mew=1.2, capsize=0, zorder=3)
        label_end(ax[1], 8, total_closed_form(8, aa), short[aa], color=INK2, dy=6 if aa == 0.0 else 0)
    ax[1].plot(Ns, np.ones(len(Ns)), color=INK2, ls="--", lw=1.6)
    ch = [r for r in rl if r["case"] == "visible chain" and r["alpha"] == 0.25]
    ax[1].errorbar([r["N"] + 0.1 for r in ch], [r["learned_total_mean"] for r in ch], yerr=[r["learned_total_sd"] for r in ch],
                   fmt="s", ms=6, color=INK2, mfc="white", mew=1.4, capsize=0, zorder=4)
    label_end(ax[1], 8, 1.0, "visible chain, any grading", color=INK2, dy=-7)
    ax[1].plot([], [], "o", color=INK2, ms=6, label="RL, blind panel (%d seeds)" % seeds)
    ax[1].plot([], [], "s", color=INK2, mfc="white", ms=6, label="RL, visible chain (α = 0.25)")
    ax[1].plot([], [], "-", color=INK2, label="equilibrium (closed form)")
    ax[1].set_xlabel("number of verifiers N"); ax[1].set_ylabel("total checking (× one verifier alone)")
    ax[1].set_title("(b) Panels add checking with N; visible chains never do", loc="left")
    ax[1].set_xlim(0.7, 11.2); ax[1].set_ylim(0.5, 8.6); ax[1].legend(fontsize=8.5, loc="upper left")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(F, "F15_npanel.png"))


# ---------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fig":          # redraw the figure from saved results
        d = json.load(open(os.path.join(R, "npanel.json"))); make_figure(d["rl"], d["seeds"]); sys.exit()
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    logf = open(os.path.join(R, "npanel_log.txt"), "w", encoding="utf-8")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    t0 = time.time()
    res = {"certificates": certify(log), "efficiency": efficiency_table()}

    # RL: equal costs, N x grading
    rl = []
    for N in (2, 3, 5):
        for aa in (0.0, 0.25, 1.0):
            fin = [marl_panel(np.full(N, aa), np.ones(N), seed=s)[0] for s in range(seeds)]
            tot = np.array([f.sum() for f in fin])
            rl.append(dict(case="equal costs", N=N, alpha=aa, theory_total=float(total_closed_form(N, aa)),
                           learned_total_mean=float(tot.mean()), learned_total_sd=float(tot.std(ddof=1)),
                           learned_efforts_seed0=[float(x) for x in fin[0]]))
            log(f"[RL] N={N} alpha={aa:.2f}: learned total {tot.mean():.3f} +- {tot.std(ddof=1):.3f} "
                f"(theory {total_closed_form(N, aa):.3f}); seed-0 efforts {np.round(fin[0], 3)}")
    # RL: unequal costs, team reward (only the cheapest should work) and unequal mixed grading (asymmetric unique NE)
    for lab, a, k in (("unequal costs, team reward", (0, 0, 0), (1.0, 1.5, 2.0)),
                      ("unequal costs and grading", (0.2, 0.5, 0.8), (1.0, 1.5, 2.0))):
        th, _ = nash(np.array(a, float), np.array(k, float))
        fin = np.array([marl_panel(np.array(a, float), np.array(k, float), seed=s)[0] for s in range(seeds)])
        rl.append(dict(case=lab, N=3, alpha=list(a), kappa=list(k), theory_efforts=[float(x) for x in th],
                       learned_efforts_mean=[float(x) for x in fin.mean(0)], learned_efforts_sd=[float(x) for x in fin.std(0, ddof=1)]))
        log(f"[RL] {lab} a={a} k={k}: learned {np.round(fin.mean(0), 3)} +- {np.round(fin.std(0, ddof=1), 3)}; theory {np.round(th, 3)}")
    # RL: the designer's grading weight steers learners to first best (N = 5, lambda = 0.5)
    N, lam = 5, 0.5; aa = alpha_star(N, lam)
    tot = np.array([marl_panel(np.full(N, aa), np.ones(N), seed=s)[0].sum() for s in range(seeds)])
    rl.append(dict(case="designed grading", N=N, lam=lam, alpha=aa, theory_total=1 / np.sqrt(lam),
                   learned_total_mean=float(tot.mean()), learned_total_sd=float(tot.std(ddof=1))))
    log(f"[RL] designed grading alpha*={aa:.4f} (N=5, lambda=0.5): learned total {tot.mean():.3f} +- {tot.std(ddof=1):.3f} "
        f"(first best {1 / np.sqrt(lam):.3f}; team reward would give 1.000)")
    # RL in the sequential visible chain
    for N in (3, 5):
        for aa in (0.0, 0.25, 1.0):
            fin = [marl_chain(np.full(N, aa), np.ones(N), seed=s)[0] for s in range(seeds)]
            tot = np.array([f.sum() for f in fin]); th = chain_closed(np.full(N, aa))
            rl.append(dict(case="visible chain", N=N, alpha=aa, theory_total=float(th.sum()), theory_efforts=[float(x) for x in th],
                           learned_total_mean=float(tot.mean()), learned_total_sd=float(tot.std(ddof=1)),
                           learned_efforts_mean=[float(x) for x in np.mean(fin, 0)]))
            log(f"[RL chain] N={N} alpha={aa:.2f}: learned total {tot.mean():.3f} +- {tot.std(ddof=1):.3f} (theory {th.sum():.3f}); "
                f"efforts {np.round(np.mean(fin, 0), 3)} vs theory {np.round(th, 3)}")
    res["rl"] = rl
    res["seeds"] = seeds
    json.dump(res, open(os.path.join(R, "npanel.json"), "w"), indent=1)

    make_figure(rl, seeds)

    # ------------------------------------------------------------------ markdown table for the report
    L = ["| Panel size N | Team reward | Mixed grading (α = 0.25) | Own-verdict grading |", "|---|---|---|---|"]
    for N in (1, 2, 3, 5, 8):
        L.append(f"| {N} | " + " | ".join(f"{total_closed_form(N, aa):.2f}" for aa in (0.0, 0.25, 1.0)) + " |")
    open(os.path.join(R, "npanel.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    log(f"done in {time.time() - t0:.0f} s")
