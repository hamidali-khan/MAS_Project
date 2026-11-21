"""Numerical certificates for every theoretical claim in the report. Writes results/theory_checks.txt"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from vegame import *

rng = np.random.default_rng(0)
out = []
def log(s):
    print(s); out.append(s)

# T1/T2: closed form of V2's effort (alpha=1, behavioural) and dominance of V1
err = 0
for _ in range(400):
    p = Params(rho=rng.uniform(), w=rng.uniform(0, .99), nu=rng.uniform(0, .5), c=rng.uniform(0, 1),
               k1=rng.uniform(.2, 3), k2=rng.uniform(.2, 3))
    t1, t2 = nash(p)
    err = max(err, abs(t2 - tau2_closed_form(p.rho, p.w, p.k2)) / tau2_closed_form(p.rho, p.w, p.k2),
              abs(t1 - 1 / np.sqrt(p.k1)) * np.sqrt(p.k1))
log(f"[T2] closed-form tau2*=sqrt((1-rho w(2-w))/k2), tau1*=1/sqrt(k1): max rel err over 400 draws = {err:.2e}")

# T1: uniqueness for general incentive weights alpha_i (Rosen weighted DSC) -- multi-start
maxd = 0; nconv = 0
for _ in range(200):
    p = Params(rho=rng.uniform(), w=rng.uniform(0, .99), nu=rng.uniform(0, .3), c=rng.uniform(0, 1),
               k1=rng.uniform(.2, 3), k2=rng.uniform(.2, 3), a1=rng.uniform(), a2=rng.uniform(),
               closure=rng.choice(["behavioral", "bayes"]))
    sols = [nash(p, t0=s) for s in [(0.05, 0.05), (5, 0.1), (0.1, 5), (3, 3)]]
    sols = np.array(sols)
    maxd = max(maxd, np.abs(sols - sols[0]).max())
log(f"[T1] uniqueness: 200 random games (random alpha_i, closures), 4 starts each: max spread of NE = {maxd:.2e}")

# Theorem 1: weighted potential game. Loss_i = f_i(tau_i) + beta_i/(tau1+tau2) + g_i(tau_-i)
def betas(p):
    if p.closure == "bayes":
        return (1 - p.a1), (p.a2 * p.rho + 1 - p.a2)
    return (1 - p.a1) * (1 - p.rho), (1 - p.a2) * (1 - p.rho)
def fs(p, t1, t2):
    if p.closure == "bayes":
        return p.a1 / t1 + p.k1 * t1, p.a2 * (1 - p.rho) / t2 + p.k2 * t2
    f1 = (p.a1 + (1 - p.a1) * p.rho * p.w ** 2) / t1 + p.k1 * t1
    f2 = (p.rho * (1 - p.w) ** 2 + p.a2 * (1 - p.rho)) / t2 + p.k2 * t2
    return f1, f2
def Phi(p, t1, t2):
    b1, b2 = betas(p); f1, f2 = fs(p, t1, t2)
    return f1 / b1 + f2 / b2 + 1 / (t1 + t2)
maxerr = 0
for _ in range(3000):
    p = Params(rho=rng.uniform(0, .99), w=rng.uniform(0, .99), nu=rng.uniform(0, .3), c=rng.uniform(0, 1),
               k1=rng.uniform(.2, 3), k2=rng.uniform(.2, 3), a1=rng.uniform(0, .99), a2=rng.uniform(0, .99),
               closure=rng.choice(["behavioral", "bayes"]))
    b1, b2 = betas(p)
    t1, t2, t1n, t2n = rng.uniform(.05, 4, 4)
    d1 = loss(0, t1n, t2, p) - loss(0, t1, t2, p) - b1 * (Phi(p, t1n, t2) - Phi(p, t1, t2))
    d2 = loss(1, t1, t2n, p) - loss(1, t1, t2, p) - b2 * (Phi(p, t1, t2n) - Phi(p, t1, t2))
    maxerr = max(maxerr, abs(d1), abs(d2))
log(f"[T1] weighted-potential identity L_i(t_i',t_-i)-L_i(t)=beta_i[Phi(t_i',t_-i)-Phi(t)]: max abs err over 3000 random games/deviations = {maxerr:.2e}")
# NE = argmin Phi
from scipy.optimize import minimize as _min
md = 0
for _ in range(100):
    p = Params(rho=rng.uniform(0, .95), w=rng.uniform(0, .95), k1=rng.uniform(.3, 3), k2=rng.uniform(.3, 3),
               a1=rng.uniform(0, .95), a2=rng.uniform(0, .95), closure=rng.choice(["behavioral", "bayes"]))
    r = _min(lambda z: Phi(p, np.exp(z[0]), np.exp(z[1])), [0, 0], method="Nelder-Mead",
             options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 5000})
    ne = np.array(nash(p)); am = np.exp(r.x)
    if am.min() > 1e-3:
        md = max(md, np.abs(ne - am).max())
log(f"[T1] NE equals argmin of the potential: max |NE - argmin Phi| over 100 random interior games = {md:.2e}")

# T2: monotonicity in rho and w
viol = 0
for _ in range(300):
    p = Params(w=rng.uniform(0.01, .99), k2=rng.uniform(.2, 3), k1=rng.uniform(.2, 3),
               a1=rng.uniform(), a2=rng.uniform(), closure=rng.choice(["behavioral", "bayes"]))
    t2s = [nash(p.copy(rho=r))[1] for r in np.linspace(0, 1, 11)]
    viol += int(np.any(np.diff(t2s) > 1e-7))
log(f"[T2] V2 effort non-increasing in rho (random alpha_i, both closures): violations {viol}/300")

# T3: pipeline MSE strictly increasing in rho (R_avg)
viol = 0
for _ in range(300):
    p = Params(w=rng.uniform(0.01, .99), nu=rng.uniform(0, .3), c=rng.uniform(0, 1), k1=rng.uniform(.2, 3),
               k2=rng.uniform(.2, 3), closure=rng.choice(["behavioral", "bayes"]))
    m = [eq_outcome(p.copy(rho=r))["mse"] for r in np.linspace(0, 1, 11)]
    viol += int(np.any(np.diff(m) <= 0))
log(f"[T3] equilibrium pipeline MSE strictly increasing in rho (alpha=1, R_avg): violations {viol}/300")

# T3 decomposition at the headline point
p = Params(rho=1.0, w=0.5, k1=1, k2=1)
d = decomposition(p)
log(f"[T3] decomposition rho=1,w=.5,k=1: misweight {d['misweight']:.4f}  destruction {d['destruction']:.4f}  effort {d['effort']:.4f}  total {d['total']:.4f}")
p = Params(rho=1.0, closure="bayes")
d = decomposition(p)
log(f"[T3] Bayes closure rho=1: misweight {d['misweight']:.4f}  effort {d['effort']:.4f}  total {d['total']:.4f}  (blind .5 -> visible 1.0)")

# T4: designer optimum; threshold lambda = 1/4 (Bayes, k=1); bang-bang comparison lam=1/2
for clos, w in [("bayes", None), ("behavioral", .5), ("behavioral", .8)]:
    row = []
    for lam in [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5]:
        p = Params(closure=clos, w=w if w else .5, lam=lam)
        r, W, _, _ = designer_opt(p, grid=101)
        row.append(f"{lam}:{r:.3f}")
    log(f"[T4] rho*(lambda) {clos} w={w}: " + " ".join(row))
# PoA
for lam in [0.25, 0.5, 1.0]:
    p = Params(closure="bayes", lam=lam)
    r, W, _, _ = designer_opt(p, grid=101)
    fb, arg = planner_opt(p)
    log(f"[T4] lam={lam}: Stackelberg W={W:.4f} at rho*={r:.3f}; first-best W={fb:.4f} at (rho,t1,t2)=({arg[0]:.2f},{arg[1]:.3f},{arg[2]:.3f}); PoA={W/fb:.4f}")

# T5: ordering flip, rho=1 behavioural: MSE(cheap first)-MSE(cheap last) = (sqrt k2 - sqrt k1)(1-w-w^2)
err = 0
for _ in range(200):
    w = rng.uniform(0, .99); ka, kb = rng.uniform(.2, 3, 2)
    A = eq_outcome(Params(rho=1, w=w, k1=ka, k2=kb))["mse"]
    B = eq_outcome(Params(rho=1, w=w, k1=kb, k2=ka))["mse"]
    err = max(err, abs((A - B) - (np.sqrt(kb) - np.sqrt(ka)) * (1 - w - w ** 2)))
log(f"[T5] ordering identity MSE(a first)-MSE(b first)=(sqrt kb - sqrt ka)(1-w-w^2): max abs err {err:.2e}; flip at w=(sqrt5-1)/2={(5**.5-1)/2:.4f}")

# T6: cascade
for w in [0.2, 0.5, 0.8]:
    rows = []
    for N in [1, 2, 3, 5, 10, 50]:
        _, mv, cv = cascade(N, w=w)
        _, md, _ = cascade(N, w=w, deanchor=True)
        _, mb, cb = cascade_blind(N)
        rows.append(f"N={N}: vis {mv:.3f} deanch {md:.3f} blind {mb:.3f}")
    log(f"[T6] w={w}: " + " | ".join(rows) + f"  floor sqrt(k)/(1+w)={1/(1+w):.3f}")
_, mb, _ = cascade(50, closure="bayes")
log(f"[T6] Bayes cascade: MSE for every N = {mb:.3f} (total precision 1/sqrt(kappa)); efforts N=5: {cascade(5, closure='bayes')[0]}")

# Incentive weights: team reward (alpha=0)
for rho in [0, .5, 1]:
    for a in [1.0, 0.5, 0.0]:
        p = Params(rho=rho, w=.5, a1=a, a2=a, k1=1, k2=1.5)
        e = eq_outcome(p)
        log(f"[INC] rho={rho} alpha={a}: t1={e['t1']:.3f} t2={e['t2']:.3f} mse={e['mse']:.3f} compute={e['compute']:.3f}")

open(os.path.join(os.path.dirname(__file__), "..", "results", "theory_checks.txt"), "w").write("\n".join(out))

# ---- additional certificates (closed-form designer, PoA band, reductions, rationale) ----
out2 = []
def log2(s):
    print(s); out2.append(s)
# T4 closed form: Bayes closure, k1=k2=k: rho* = (1-s^2)/(1-lam s^2), s = 1/sqrt(lam) - 1, lam in [1/4,1]
err = 0
for lam in np.linspace(0.27, 0.97, 15):
    for k in [0.5, 1.0, 2.0]:
        p = Params(closure="bayes", lam=lam, k1=k, k2=k)
        r_num, _, _, _ = designer_opt(p, grid=201)
        s = 1 / np.sqrt(lam) - 1
        r_cf = (1 - s ** 2) / (1 - lam * s ** 2)
        err = max(err, abs(r_num - r_cf))
log2(f"[T4] closed form rho*(lam)=(1-s^2)/(1-lam s^2), s=1/sqrt(lam)-1 (Bayes, k1=k2): max |numeric-closed| = {err:.2e}")
# PoA band: information design alone attains first best iff lam in [1/4, 1]
rows = []
for lam in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]:
    p = Params(closure="bayes", lam=lam)
    r, W, _, _ = designer_opt(p, grid=201)
    fb = 2 * np.sqrt(lam)
    pred = (0.5 + 2 * lam) / fb if lam < .25 else ((1 + lam) / fb if lam > 1 else 1.0)
    rows.append(f"lam={lam}: PoA={W/fb:.4f} (pred {pred:.4f})")
log2("[T4] PoA of disclosure-only design (Bayes, k=1): " + "; ".join(rows))
for w in [0.3, 0.5, 0.8]:
    rows = []
    for lam in [0.1, 0.25, 0.5, 1.0]:
        p = Params(w=w, lam=lam)
        r, W, _, _ = designer_opt(p, grid=101)
        rows.append(f"lam={lam}: rho*={r:.2f} PoA={W/(2*np.sqrt(lam)):.3f}")
    log2(f"[T4] behavioural w={w}: " + "; ".join(rows))
# Reductions
p = Params(closure="bayes", rho=1.0)
t1, t2 = 1.0, 0.7
log2(f"[R1] Dekel-Piccione analogue (Bayes, fixed effort): MSE visible {pipeline_mse(t1,t2,p):.6f} = blind {pipeline_mse(t1,t2,p.copy(rho=0)):.6f}")
log2(f"[R2] Ali-2018 analogue (Bayes, endogenous, rho=1, k1=k2=1): tau2* = {nash(p)[1]:.4f} (= max(0, 1/sqrt(k)-tau1) = 0)")
log2(f"[R3] Gershkov-Szentes analogue: for lam <= 1/4 hiding is optimal: rho*(0.2) = {designer_opt(Params(closure='bayes', lam=0.2), grid=101)[0]:.3f}")
# Rationale disclosure (focus gain theta): effective precision (1-w)sqrt(1+theta)/sqrt(k2); MSE beats blind-avg iff theta > [(1-w)/(1/2-w^2)]^2 - 1
err = 0; agree = 0; tot = 0
for _ in range(300):
    w = rng.uniform(0, .69); th = rng.uniform(0, 8)
    p = Params(rho=1, w=w, theta=th)
    t1, t2 = nash(p)
    err = max(err, abs((1 + th) * t2 - (1 - w) * np.sqrt(1 + th)))
    better = eq_outcome(p)["mse"] < eq_outcome(p.copy(rho=0))["mse"]
    pred = th > ((1 - w) / (0.5 - w ** 2)) ** 2 - 1
    agree += int(better == pred); tot += 1
log2(f"[P7] rationale: effective precision formula max err {err:.2e}; complement condition theta>theta*(w) predicts sign in {agree}/{tot} random cases")
open(os.path.join(os.path.dirname(__file__), "..", "results", "theory_checks.txt"), "a").write("\n" + "\n".join(out2))
