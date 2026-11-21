"""Learning dynamics for the Visibility-Effort Verification Game.
  1. best-response dynamics (Gauss-Seidel)          -- deterministic, uses closed losses
  2. projected gradient play                         -- continuous-time-like, uses closed losses
  3. log-linear learning (Blume 1993; Marden-Shamma)  -- discretised efforts, noisy best response
  4. multi-agent policy-gradient RL (REINFORCE)       -- agents only see SAMPLED rewards from
     simulated verification episodes; models RL post-training of LLM verifiers. V2's policy is
     conditioned on whether it sees V1's verdict, and (optionally) V2 also learns its anchoring
     weight w ("learned deference").
"""
import numpy as np
from vegame import Params, loss, nash, best_response, EPS


def gradient_play(p, t0=(2.5, 2.0), eta=0.02, steps=6000):
    t = np.array(t0, float)
    path = [t.copy()]
    h = 1e-6
    for _ in range(steps):
        g1 = (loss(0, t[0] + h, t[1], p) - loss(0, t[0] - h, t[1], p)) / (2 * h)
        g2 = (loss(1, t[0], t[1] + h, p) - loss(1, t[0], t[1] - h, p)) / (2 * h)
        t = np.maximum(t - eta * np.array([g1, g2]), 1e-4)
        path.append(t.copy())
    return np.array(path)


def log_linear(p, grid=np.linspace(0.02, 2.0, 100), beta=200.0, steps=20000, seed=0):
    """Asynchronous log-linear learning: one random player revises per step, choosing effort
    with prob ~ exp(-beta * loss)."""
    rng = np.random.default_rng(seed)
    a = [rng.integers(len(grid)), rng.integers(len(grid))]
    path = []
    for _ in range(steps):
        i = rng.integers(2)
        if i == 0:
            L = np.array([loss(0, g, grid[a[1]], p) for g in grid])
        else:
            L = np.array([loss(1, grid[a[0]], g, p) for g in grid])
        z = -beta * (L - L.min())
        pr = np.exp(z); pr /= pr.sum()
        a[i] = rng.choice(len(grid), p=pr)
        path.append((grid[a[0]], grid[a[1]]))
    return np.array(path)


# ----------------------------------------------------------------------------------------
# Multi-agent policy-gradient RL on sampled verification episodes
# ----------------------------------------------------------------------------------------
class GaussPolicy:
    """Gaussian policy over an unconstrained parameter (log-effort or logit-weight)."""
    def __init__(self, mu0, sig=0.35, lr=0.03):
        self.mu, self.sig, self.lr = float(mu0), sig, lr
        self.m, self.v, self.t = 0.0, 0.0, 0  # Adam state

    def sample(self, n, rng):
        return self.mu + self.sig * rng.standard_normal(n)

    def update(self, x, adv):
        g = np.mean(adv * (x - self.mu) / self.sig ** 2)   # ascent direction on E[reward]
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        mh, vh = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        self.mu += self.lr * mh / (np.sqrt(vh) + 1e-8)


def marl(rho=1.0, w=0.5, kappa=(1.0, 1.0), c=0.3, alpha=(1.0, 1.0), learn_w=False,
         iters=3000, batch=4096, seed=0, tau_min=1e-3, tau_max=20.0, scale=1.0):
    """Independent REINFORCE learners. Each episode: Y=0, u~N(0,c), X_i = u + e_i/sqrt(tau_i).
    V2 has separate policies for the blind and visible contexts (it observes the context).
    Rewards: r_i = -[alpha_i (own err)^2 + (1-alpha_i)(pipeline err)^2] - kappa_i tau_i.
    Pipeline output: visible -> V2's report; blind -> optimal precision-weighted average."""
    rng = np.random.default_rng(seed)
    P1 = GaussPolicy(0.0)
    P2b = GaussPolicy(0.0)
    P2v = GaussPolicy(0.0)
    PW = GaussPolicy(0.0, sig=0.4) if learn_w else None
    hist = []
    k1, k2 = kappa
    a1, a2 = alpha
    for it in range(iters):
        z1 = P1.sample(batch, rng); t1 = np.clip(np.exp(z1), tau_min, tau_max)
        vis = rng.random(batch) < rho
        z2b = P2b.sample(batch, rng); z2v = P2v.sample(batch, rng)
        z2 = np.where(vis, z2v, z2b); t2 = np.clip(np.exp(z2), tau_min, tau_max)
        if learn_w:
            zw = PW.sample(batch, rng); ww = 1 / (1 + np.exp(-zw))
        else:
            ww = np.full(batch, w)
        u = rng.normal(0, np.sqrt(c), batch) if c > 0 else np.zeros(batch)
        x1 = u + rng.standard_normal(batch) / np.sqrt(t1)
        x2 = u + rng.standard_normal(batch) / np.sqrt(t2)
        m1 = x1
        m2 = np.where(vis, (1 - ww) * x2 + ww * m1, x2)
        out = np.where(vis, m2, (t1 * m1 + t2 * m2) / (t1 + t2))
        r1 = -scale * (a1 * m1 ** 2 + (1 - a1) * out ** 2) - k1 * t1
        r2 = -scale * (a2 * m2 ** 2 + (1 - a2) * out ** 2) - k2 * t2
        # baselines (per-context means) reduce variance
        P1.update(z1, r1 - r1.mean())
        if (~vis).sum() > 10:
            rb = r2[~vis]; P2b.update(z2b[~vis], rb - rb.mean())
        if vis.sum() > 10:
            rv = r2[vis]; P2v.update(z2v[vis], rv - rv.mean())
            if learn_w:
                PW.update(zw[vis], rv - rv.mean())
        hist.append((np.exp(P1.mu), np.exp(P2b.mu), np.exp(P2v.mu),
                     (1 / (1 + np.exp(-PW.mu))) if learn_w else w,
                     float(np.mean(out ** 2)), float(np.mean(k1 * t1 + k2 * t2))))
    return np.array(hist)
