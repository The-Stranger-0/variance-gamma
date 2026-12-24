"""Daily log-return models, all fitted by maximum likelihood on returns in PERCENT (r = 100*ln(P_t/P_{t-1})).

Each model exposes: fit(x) -> params, logpdf(x, params) -> per-observation log density, n_params, and a sampler for QQ plots.
  gbm     : Normal(mu, sigma)  -- what Black-Scholes/geometric Brownian motion implies for log returns
  student : location-scale Student-t(mu, sigma, nu)
  merton  : Merton jump diffusion over one day = Poisson(lam) mixture of normals; a jump adds N(muJ, sigJ^2)
  vg      : Variance Gamma = mu + theta*G + sigma*sqrt(G)*Z, G ~ Gamma(shape 1/nu, scale nu)  (mean 1, variance nu)
GARCH(1,1)-t (conditional model) lives in garch.py because it needs the filtering recursion.
"""
import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln, kve, logsumexp

VG_FLOOR = 1e-3   # |x-mu| floor in percent (0.1bp). The VG density is unbounded at mu only when nu >= 2 (gamma shape 1/nu <= 1/2); for
                  # the fitted nu ~ 1.06 it is finite there, so the floor is inactive. It is a guard in case the optimiser wanders to
                  # nu >= 2, where placing mu on a data point would make the likelihood unbounded (see docs/phase3_notes.md).


# ------------------------------ log-densities ------------------------------
def normal_logpdf(x, p):
    mu, sigma = p; return stats.norm.logpdf(x, mu, sigma)


def student_logpdf(x, p):
    mu, sigma, nu = p; return stats.t.logpdf(x, nu, mu, sigma)


def merton_logpdf(x, p, nmax=15):
    mu, sigma, lam, muj, sigj = p
    n = np.arange(nmax + 1)
    logw = -lam + n * np.log(lam) - gammaln(n + 1)                         # Poisson weights
    m = mu + n * muj; v = sigma**2 + n * sigj**2                          # mean/variance of the normal given n jumps
    comp = logw[None, :] + stats.norm.logpdf(np.asarray(x)[:, None], m[None, :], np.sqrt(v)[None, :])
    return logsumexp(comp, axis=1)


def vg_logpdf(x, p):
    mu, sigma, theta, nu = p
    y = np.asarray(x) - mu
    y = np.where(np.abs(y) < VG_FLOOR, VG_FLOOR, y)
    c = 2 * sigma**2 / nu + theta**2
    order = 1 / nu - 0.5
    z = np.sqrt(y**2 * c) / sigma**2
    logK = np.log(kve(order, z)) - z                                       # log of modified Bessel K_order(z), stable
    return (np.log(2) + theta * y / sigma**2 - np.log(nu) / nu - 0.5 * np.log(2 * np.pi) - np.log(sigma) - gammaln(1 / nu)
            + (1 / (2 * nu) - 0.25) * np.log(y**2 / c) + logK)


# ------------------------------ samplers (for QQ plots / tests) ------------------------------
def sample(model, p, n, rng):
    if model == "gbm": return rng.normal(p[0], p[1], n)
    if model == "student": return p[0] + p[1] * rng.standard_t(p[2], n)
    if model == "merton":
        mu, sigma, lam, muj, sigj = p; k = rng.poisson(lam, n)
        return mu + sigma * rng.standard_normal(n) + k * muj + np.sqrt(k) * sigj * rng.standard_normal(n)
    if model == "vg":
        mu, sigma, theta, nu = p; g = rng.gamma(1 / nu, nu, n)
        return mu + theta * g + sigma * np.sqrt(g) * rng.standard_normal(n)
    raise ValueError(model)


# ------------------------------ fitting ------------------------------
# Optimisation is done on unconstrained / log-transformed parameters with several starts; the best optimum is kept.
def _minimise(nll, starts, bounds=None):
    best = None
    for s0 in starts:
        for method in ("L-BFGS-B", "Nelder-Mead"):
            try:
                r = optimize.minimize(nll, s0, method=method, bounds=bounds if method == "L-BFGS-B" else None,
                                      options=dict(maxiter=4000, maxfun=20000) if method == "L-BFGS-B" else dict(maxiter=8000, xatol=1e-7, fatol=1e-9))
            except (ValueError, FloatingPointError):
                continue
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
    return best


def fit_gbm(x):
    return np.array([x.mean(), x.std()])


def fit_student(x):
    f = lambda q: -student_logpdf(x, (q[0], np.exp(q[1]), 2 + np.exp(q[2]))).sum()
    r = _minimise(f, [[x.mean(), np.log(x.std() * 0.7), np.log(m)] for m in (2, 4, 8)])
    return np.array([r.x[0], np.exp(r.x[1]), 2 + np.exp(r.x[2])])


def fit_merton(x):
    sd, mu0 = x.std(), x.mean()
    def f(q):
        p = (q[0], np.exp(q[1]), np.exp(q[2]), q[3], np.exp(q[4]))
        if p[2] > 3: return 1e12
        return -merton_logpdf(x, p).sum()
    starts = [[mu0, np.log(sd * s), np.log(l), mj, np.log(sd * sj)]
              for s in (0.7,) for l in (0.05, 0.3) for mj in (-0.5, 0.0) for sj in (2.5,)]
    r = _minimise(f, starts)
    q = r.x; return np.array([q[0], np.exp(q[1]), np.exp(q[2]), q[3], np.exp(q[4])])


def fit_vg(x):
    sd, mu0 = x.std(), x.mean()
    def f(q):
        p = (q[0], np.exp(q[1]), q[2], np.exp(q[3]))
        if p[3] > 50 or p[3] < 1e-4: return 1e12
        ll = vg_logpdf(x, p).sum()
        return -ll if np.isfinite(ll) else 1e12
    starts = [[mu0, np.log(sd), th, np.log(nu)] for th in (-0.1, 0.0, 0.1) for nu in (0.3, 1.0, 3.0)]
    r = _minimise(f, starts)
    q = r.x; return np.array([q[0], np.exp(q[1]), q[2], np.exp(q[3])])


MODELS = {  # name: (fit, logpdf, n_params, parameter names)
    "gbm": (fit_gbm, normal_logpdf, 2, ["mu", "sigma"]),
    "student": (fit_student, student_logpdf, 3, ["mu", "sigma", "nu"]),
    "merton": (fit_merton, merton_logpdf, 5, ["mu", "sigma", "lambda", "muJ", "sigmaJ"]),
    "vg": (fit_vg, vg_logpdf, 4, ["mu", "sigma", "theta", "nu"]),
}
