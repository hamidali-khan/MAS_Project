// Verification game engine: the model of the report (Sections 2-4), in plain JavaScript.
// Used by the simulator page and testable with Node (module.exports at the bottom).
const Engine = (() => {
  const EPS = 1e-6, TMAX = 20;

  // ---------- random numbers (seeded, so every run of an example is reproducible) ----------
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussFactory(r) {
    let spare = null;
    return () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u = 0; while (u === 0) u = r();
      const v = r(), m = Math.sqrt(-2 * Math.log(u));
      spare = m * Math.sin(2 * Math.PI * v);
      return m * Math.cos(2 * Math.PI * v);
    };
  }

  // ---------- one-dimensional minimisation of a convex function (golden section) ----------
  function argminConvex(f, lo, hi, iters = 80) {
    const g = (Math.sqrt(5) - 1) / 2;
    let a = lo, b = hi, x1 = b - g * (b - a), x2 = a + g * (b - a), f1 = f(x1), f2 = f(x2);
    for (let i = 0; i < iters; i++) {
      if (f1 < f2) { b = x2; x2 = x1; f2 = f1; x1 = b - g * (b - a); f1 = f(x1); }
      else { a = x1; x1 = x2; f1 = f2; x2 = a + g * (b - a); f2 = f(x2); }
    }
    const x = (a + b) / 2;
    return [lo, x, hi].reduce((best, t) => (f(t) < f(best) ? t : best), x);
  }

  // =====================  TWO CHECKERS  =====================
  // p = {rho, w, bayes, k1, k2, c, a1, a2, lam}
  function parts(p, t1, t2) {
    const T = t1 + t2;
    const w = p.bayes ? t1 / T : p.w;
    const vis = p.c + (1 - w) ** 2 / t2 + (w * w) / t1;   // shown: checker 2's report is the output
    const blind = p.c + 1 / T;                             // blind: the designer pools both reports
    const pipe = p.rho * vis + (1 - p.rho) * blind;
    const own1 = p.c + 1 / t1;
    const own2 = p.rho * vis + (1 - p.rho) * (p.c + 1 / t2);
    return { w, vis, blind, pipe, own1, own2 };
  }
  function loss(p, i, t1, t2) {
    const q = parts(p, t1, t2);
    return i === 1 ? p.a1 * q.own1 + (1 - p.a1) * q.pipe + p.k1 * t1
                   : p.a2 * q.own2 + (1 - p.a2) * q.pipe + p.k2 * t2;
  }
  const br1 = (p, t2) => argminConvex(t => loss(p, 1, t, t2), EPS, TMAX);
  const br2 = (p, t1) => argminConvex(t => loss(p, 2, t1, t), EPS, TMAX);

  // Sequential best-response dynamics (one checker at a time). Returns the path, too.
  function equilibrium2(p, start = [0.25, 2.5], maxIt = 300) {
    let [t1, t2] = start; const path = [[t1, t2]];
    for (let it = 0; it < maxIt; it++) {
      const n1 = br1(p, t2), n2 = br2(p, n1);
      path.push([n1, t2], [n1, n2]);
      const d = Math.abs(n1 - t1) + Math.abs(n2 - t2);
      t1 = n1; t2 = n2;
      if (d < 1e-11) break;
    }
    return { t1, t2, path };
  }
  // Projected gradient play on log-effort (each checker follows its own loss gradient).
  function gradientPlay(p, start = [0.25, 2.5], steps = 160, eta = 0.12) {
    let x1 = Math.log(start[0]), x2 = Math.log(start[1]); const path = [[start[0], start[1]]];
    const h = 1e-5, lo = Math.log(EPS), hi = Math.log(TMAX);
    for (let s = 0; s < steps; s++) {
      const t1 = Math.exp(x1), t2 = Math.exp(x2);
      const g1 = (loss(p, 1, Math.exp(x1 + h), t2) - loss(p, 1, Math.exp(x1 - h), t2)) / (2 * h);
      const g2 = (loss(p, 2, t1, Math.exp(x2 + h)) - loss(p, 2, t1, Math.exp(x2 - h))) / (2 * h);
      x1 = Math.min(hi, Math.max(lo, x1 - eta * g1));
      x2 = Math.min(hi, Math.max(lo, x2 - eta * g2));
      path.push([Math.exp(x1), Math.exp(x2)]);
    }
    return path;
  }
  function summary2(p) {
    const e = equilibrium2(p), q = parts(p, e.t1, e.t2);
    const compute = p.k1 * e.t1 + p.k2 * e.t2;
    const W = q.pipe + p.lam * compute;
    const kmin = Math.min(p.k1, p.k2);
    const Wfb = p.c + 2 * Math.sqrt(p.lam * kmin);          // first best: blind pooling, cheaper checker only
    const blindEq = equilibrium2({ ...p, rho: 0 });
    return { ...e, ...q, compute, W, Wfb, poa: W / Wfb, t2blind: blindEq.t2 };
  }
  // The designer's problem: loss at the checkers' equilibrium for each disclosure level.
  function designerCurve(p, n = 51) {
    const out = [];
    let start = [0.25, 2.5];
    for (let i = 0; i < n; i++) {
      const rho = i / (n - 1), q = { ...p, rho };
      const e = equilibrium2(q, start); start = [e.t1, Math.max(e.t2, 1e-3)];
      const pr = parts(q, e.t1, e.t2), compute = p.k1 * e.t1 + p.k2 * e.t2;
      out.push({ rho, t1: e.t1, t2: e.t2, pipe: pr.pipe, compute, W: pr.pipe + p.lam * compute });
    }
    const best = out.reduce((b, r) => (r.W < b.W - 1e-12 ? r : b), out[0]);
    return { curve: out, best };
  }
  // One round of the game in play: an item arrives, both checkers read it, the coin decides visibility.
  function playRound(p, t1, t2, r, gauss) {
    const sd = t => 1 / Math.sqrt(Math.max(t, EPS));
    const Y = gauss(), u = Math.sqrt(p.c) * gauss();
    const X1 = Y + u + sd(t1) * gauss(), X2 = Y + u + sd(t2) * gauss();
    const coin = r(), shown = coin < p.rho;
    const w = p.bayes ? t1 / (t1 + t2) : p.w;
    let m2, out;
    if (shown) { m2 = (1 - w) * X2 + w * X1; out = m2; }
    else { m2 = X2; out = (t1 * X1 + t2 * X2) / (t1 + t2); }
    return { Y, u, X1, X2, m1: X1, m2, w, coin, shown, out, err: out - Y,
             correct: (out > 0) === (Y > 0), v1: X1 > 0, v2: m2 > 0, truth: Y > 0 };
  }

  // =====================  N CHECKERS  =====================
  // Best response in the blind panel: solve alpha/t^2 + (1-alpha)/(S+t)^2 = kappa.
  function panelBR(alpha, kappa, S) {
    if (alpha <= 0) return Math.max(0, 1 / Math.sqrt(kappa) - S);
    const f = t => alpha / (t * t) + (1 - alpha) / ((S + t) ** 2) - kappa;
    let lo = 1e-9, hi = 1 / Math.sqrt(kappa);
    for (let i = 0; i < 90; i++) { const m = (lo + hi) / 2; if (f(m) > 0) lo = m; else hi = m; }
    return (lo + hi) / 2;
  }
  function panelEquilibrium(alpha, kappa, sweeps = 400) {
    const N = alpha.length; const t = alpha.map(() => 0.3);
    for (let s = 0; s < sweeps; s++) {
      let d = 0;
      for (let i = 0; i < N; i++) {
        const S = t.reduce((a, b) => a + b, 0) - t[i], n = panelBR(alpha[i], kappa[i], S);
        d += Math.abs(n - t[i]); t[i] = n;
      }
      if (d < 1e-12) break;
    }
    return t;
  }
  // Visible chain, equal costs, Bayes closure: stage k<N tops up to sqrt(alpha_k/kappa), the last to 1/sqrt(kappa).
  function chainEquilibrium(alpha, kappa) {
    const N = alpha.length, t = []; let S = 0;
    for (let k = 0; k < N; k++) {
      const target = k === N - 1 ? 1 / Math.sqrt(kappa) : Math.sqrt(alpha[k] / kappa);
      t.push(Math.max(0, target - S)); S += t[k];
    }
    return t;
  }
  function welfareN(c, lam, kappa, t) {
    const T = t.reduce((a, b) => a + b, 0);
    return c + 1 / Math.max(T, EPS) + lam * t.reduce((a, ti, i) => a + kappa[i] * ti, 0);
  }

  // =====================  LEARNING (multi-agent REINFORCE) =====================
  function adam(lr) {
    let m = 0, v = 0, k = 0;
    return (g, scale) => { k++; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g;
      return scale * lr * (m / (1 - 0.9 ** k)) / (Math.sqrt(v / (1 - 0.999 ** k)) + 1e-8); };
  }
  // Independent learners. Each agent j has a Gaussian policy over a real parameter (log effort, or
  // log target in the chain, or logit anchoring). `episode(theta)` returns the reward of every agent.
  function makeLearner({ init, episode, B = 2048, updates = 1200, lr = 0.03, sig0 = 0.35, sig1 = 0.08, seed = 7 }) {
    const r = rng(seed), gauss = gaussFactory(r);
    const P = init.length, mu = init.slice(), opt = init.map(() => adam(lr));
    let it = 0;
    const thetas = new Float64Array(P);
    return {
      mu, get it() { return it; }, updates,
      step(nSteps) {
        for (let s = 0; s < nSteps && it < updates; s++, it++) {
          const frac = it / Math.max(1, updates - 1);
          const sig = sig0 * Math.pow(sig1 / sig0, frac);
          const lrScale = Math.pow(0.08, frac);               // step size decays 12x over training
          const sumR = new Float64Array(P), sumRZ = new Float64Array(P), sumZ = new Float64Array(P);
          for (let b = 0; b < B; b++) {
            const z = new Float64Array(P);
            for (let j = 0; j < P; j++) { z[j] = gauss(); thetas[j] = mu[j] + sig * z[j]; }
            const rew = episode(thetas, gauss, r);
            for (let j = 0; j < P; j++) { const rj = rew[j]; sumR[j] += rj; sumRZ[j] += rj * z[j]; sumZ[j] += z[j]; }
          }
          for (let j = 0; j < P; j++) {
            // baseline-corrected score-function gradient: Cov(r, z) / sig
            const g = (sumRZ[j] - (sumR[j] * sumZ[j]) / B) / B / sig;
            mu[j] += opt[j](g, lrScale);
          }
        }
        return it >= updates;
      },
    };
  }
  // Blind panel: agent i picks log effort; rewards are sampled squared errors plus compute.
  function panelLearner({ alpha, kappa, c, seed, updates, B }) {
    const N = alpha.length, sc = Math.sqrt(c), tau = new Float64Array(N), m = new Float64Array(N), out = new Float64Array(N);
    return makeLearner({ init: alpha.map(() => Math.log(0.4)), seed, updates, B,
      episode(th, gauss) {
        const u = sc * gauss(); let T = 0, num = 0;
        for (let i = 0; i < N; i++) { tau[i] = Math.exp(th[i]); m[i] = u + gauss() / Math.sqrt(tau[i]); T += tau[i]; num += tau[i] * m[i]; }
        const y = num / T;
        for (let i = 0; i < N; i++) out[i] = -(alpha[i] * m[i] * m[i] + (1 - alpha[i]) * y * y) - kappa[i] * tau[i];
        return out;
      } });
  }
  // Visible chain: agent k picks a log target precision; it checks until the report it passes on reaches it.
  function chainLearner({ alpha, kappa, c, seed, updates, B }) {
    const N = alpha.length, sc = Math.sqrt(c), m = new Float64Array(N), tau = new Float64Array(N), out = new Float64Array(N);
    return makeLearner({ init: alpha.map(() => Math.log(0.4)), seed, updates, B,
      episode(th, gauss) {
        const u = sc * gauss(); let S = 0, rep = 0;
        for (let k = 0; k < N; k++) {
          tau[k] = Math.max(0, Math.exp(th[k]) - S);
          if (tau[k] > 0) { const x = u + gauss() / Math.sqrt(tau[k]); rep = S > 0 ? (S * rep + tau[k] * x) / (S + tau[k]) : x; S += tau[k]; }
          m[k] = S > 0 ? rep : u + 1e3 * gauss();
        }
        const y = m[N - 1];
        for (let k = 0; k < N; k++) out[k] = -(alpha[k] * m[k] * m[k] + (1 - alpha[k]) * y * y) - kappa[k] * tau[k];
        return out;
      } });
  }
  // Two checkers, verdict always shown; checker 2 also learns how much to trust it (w).
  // mode 'own': each is graded on its own verdict. mode 'pipeline': both get the pipeline outcome / lambda.
  function deferenceLearner({ k1, k2, c, lam, mode, seed, updates, B }) {
    const sc = Math.sqrt(c), out = new Float64Array(3);
    return makeLearner({ init: [Math.log(0.5), Math.log(0.5), 0], seed, updates, B,
      episode(th, gauss) {
        const t1 = Math.exp(th[0]), t2 = Math.exp(th[1]), w = 1 / (1 + Math.exp(-th[2]));
        const u = sc * gauss(), m1 = u + gauss() / Math.sqrt(t1), x2 = u + gauss() / Math.sqrt(t2);
        const m2 = (1 - w) * x2 + w * m1;
        if (mode === 'own') { out[0] = -m1 * m1 - k1 * t1; out[1] = out[2] = -m2 * m2 - k2 * t2; }
        else { const L = (m2 * m2) / lam; out[0] = -L - k1 * t1; out[1] = out[2] = -L - k2 * t2; }
        return out;
      } });
  }

  return { rng, gaussFactory, parts, loss, equilibrium2, gradientPlay, summary2, designerCurve, playRound,
           panelBR, panelEquilibrium, chainEquilibrium, welfareN, panelLearner, chainLearner, deferenceLearner };
})();
if (typeof module !== 'undefined') module.exports = Engine;
