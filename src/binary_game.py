"""Binary-verdict extension: shared blind spots DO enter equilibrium effort.
Item is 'deceptive' w.p. c (both verifiers' evidence points to the wrong verdict; effort cannot help),
otherwise verifier i is right w.p. p(tau) = 1 - exp(-tau)/2. When V2 is shown V1's verdict and they
disagree, V2 switches to V1's verdict w.p. a (follow-rate). Own-verdict grading: U_i = P(i right) - k_i tau_i.
Closed forms (interior):  tau1* = ln((1-c)/(2 k1)),  tau2*(shown) = ln((1-c)(1-a)/(2 k2)),
tau2*(blind) = ln((1-c)/(2 k2)). Complete rubber-stamping (tau2*=0) iff a >= 1 - 2 k2/(1-c).
Shown-pipeline accuracy loss vs blind V2 = a*k (k1=k2=k), compute saving = -k ln(1-a);
disclosure optimal iff lam >= a / ln(1/(1-a))."""
import numpy as np
from scipy.optimize import minimize_scalar


def p(t):
    return 1 - 0.5 * np.exp(-t)


def acc_shown(t1, t2, a, c):
    return (1 - c) * ((1 - a) * p(t2) + a * p(t1))


def br(f):
    r = minimize_scalar(lambda t: -f(t), bounds=(0, 30), method="bounded", options={"xatol": 1e-10})
    return r.x


def equilibrium(a, c, k1=0.1, k2=0.1):
    t1 = br(lambda t: (1 - c) * p(t) - k1 * t)
    t2s = br(lambda t: acc_shown(t1, t, a, c) - k2 * t)
    t2b = br(lambda t: (1 - c) * p(t) - k2 * t)
    return t1, t2s, t2b


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    err = 0; err_loss = 0
    for _ in range(300):
        a, c = rng.uniform(0, .6), rng.uniform(0, .5); k = rng.uniform(.02, .15)
        t1, t2s, t2b = equilibrium(a, c, k, k)
        cf = lambda x: max(0.0, np.log(x))
        err = max(err, abs(t1 - cf((1 - c) / (2 * k))), abs(t2s - cf((1 - c) * (1 - a) / (2 * k))),
                  abs(t2b - cf((1 - c) / (2 * k))))
        if (1 - c) * (1 - a) / (2 * k) > 1:
            loss = (1 - c) * p(t2b) - acc_shown(t1, t2s, a, c)
            err_loss = max(err_loss, abs(loss - a * k))
    print(f"closed-form efforts: max err {err:.2e}; accuracy loss = a*k: max err {err_loss:.2e}")
    for c in [0, .2, .4]:
        k = 0.1
        print(f"c={c}: rubber-stamp threshold a* = 1-2k/(1-c) = {1-2*k/(1-c):.3f};",
              "efforts (a=0.3):", [round(x, 3) for x in equilibrium(0.3, c, k, k)])
    for a in [0.1, 0.3, 0.5]:
        print(f"a={a}: disclose iff lam >= {a/np.log(1/(1-a)):.3f}")
