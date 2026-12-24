"""European option pricing under exponential Levy models. Production pricers: Black-76 closed form (bs), a gamma mixture of Black prices (vg) and Merton's Poisson-mixture series (merton);
the COS method (Fang & Oosterlee 2008) is kept only as a cross-check ("vg_cos", "merton_cos"; and for bs).

Setup (all in FORWARD terms, so rates/dividends drop out): F_T = F * exp(Z), Z = X_T + w*T, where X_T is the Levy increment over T years
and the drift w makes E[exp(Z)] = 1 (martingale correction). Option price = df * E[payoff(F_T)].

COS idea in words (cross-check implementation): expand the (unknown) density of ln(F_T/K) in a cosine series on a finite interval [a,b]; the cosine coefficients are
exactly the characteristic function (CF) evaluated on a grid, and the payoff's cosine coefficients are known in closed form. So the price
is a short sum of CF values times payoff coefficients; N~1000 terms gives ~1e-8 accuracy for smooth densities.

Models (annualised parameters; T in years):
  bs     : sigma
  vg     : sigma, nu, theta      X_T = theta*G + sigma*sqrt(G)*W, G ~ Gamma(shape T/nu, scale nu)
  merton : sigma, lam, muj, sigj Brownian motion + Poisson(lam) jumps with N(muj, sigj^2) log-jump sizes

VG is priced as a gamma mixture of Black prices (below), NOT with COS: COS needs a truncation interval, and for VG (exponential tails, a rough characteristic function when T/nu is
small) no interval/N choice was accurate across the calibration box (errors of 0.7-3.7 vol pts at nu 0.5-1, 7 days; found in the third review, and a first "cap" at 10 sd silently
cut tail mass). The mixture needs neither and agrees with the independent Lewis Fourier integral to <= 0.01 vol pt over a 560-point grid sigma 0.05-0.6, nu 0.005-1, theta -1.5..0.6, 7-90 days.
Merton is priced with Merton's (1976) own series, NOT the COS method: given n jumps the log-return is exactly normal, so the price is a
Poisson(lam*T)-weighted sum of Black-76 prices. It has no truncation interval, so no overflow or lost tail mass at extreme parameters (an interval wide
enough for sigj ~ 0.8 makes exp(b) overflow and cost up to ~6 vol pts at N=512; found in the second review). The COS versions are kept as models
"merton_cos" and "vg_cos" (cross-checks only; do not calibrate with them) so independent algorithms can be tested against each other.
"""
import numpy as np
from scipy.stats import norm, poisson
from scipy.special import gammaln, gammainc

L_TRUNC = 12.0
N_COS = 1024


# -------- characteristic functions of Z = X_T + w T, with w from the martingale condition --------
def _cf_bs(u, T, p):
    (s,) = p
    return np.exp(1j * u * (-0.5 * s**2 * T) - 0.5 * s**2 * T * u**2)


def _cf_vg(u, T, p):
    s, nu, th = p
    w = np.log(1 - th * nu - 0.5 * s**2 * nu) / nu                       # needs 1 - th*nu - s^2*nu/2 > 0
    return np.exp(1j * u * w * T) * (1 - 1j * th * nu * u + 0.5 * s**2 * nu * u**2) ** (-T / nu)


def _cf_merton(u, T, p):
    s, lam, mj, sj = p
    k = np.exp(mj + 0.5 * sj**2) - 1
    drift = -0.5 * s**2 - lam * k
    return np.exp(T * (1j * u * drift - 0.5 * s**2 * u**2 + lam * (np.exp(1j * u * mj - 0.5 * sj**2 * u**2) - 1)))


def _cumulants(model, T, p):
    """(c1, c2, c4) of Z, used only to choose the truncation interval."""
    if model == "bs":
        (s,) = p; return -0.5 * s**2 * T, s**2 * T, 0.0
    if model in ("vg", "vg_cos"):
        s, nu, th = p
        w = np.log(1 - th * nu - 0.5 * s**2 * nu) / nu
        return (th + w) * T, (s**2 + th**2 * nu) * T, T * (3 * s**4 * nu + 12 * th**2 * s**2 * nu**2 + 6 * th**4 * nu**3)
    if model in ("merton", "merton_cos"):
        s, lam, mj, sj = p; k = np.exp(mj + 0.5 * sj**2) - 1
        return T * (-0.5 * s**2 - lam * k + lam * mj), T * (s**2 + lam * (mj**2 + sj**2)), T * lam * (mj**4 + 6 * mj**2 * sj**2 + 3 * sj**4)
    raise ValueError(model)


CF = {"bs": _cf_bs, "vg": _cf_vg, "vg_cos": _cf_vg, "merton": _cf_merton, "merton_cos": _cf_merton}

_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)


def vg_mixture(p, F, K, T, df, is_call=None, panels=48, g_lo=1e-16):
    """VG price as a mixture of Black prices over the gamma clock G ~ Gamma(shape a=T/nu, scale nu): given G=g, Z = ln(F_T/F) is N(w T + theta g, sigma^2 g), so the
    conditional price is Black-76 on forward F*exp(w T + (theta + sigma^2/2) g) with total variance sigma^2 g. The integral over g is done in s = ln g (where the
    integrand is smooth) with 48 Gauss-Legendre panels x 12 nodes from g=1e-16 to far into the tail; the gamma mass below 1e-16 (large when T/nu is small: the density
    piles up at 0) is lumped at g=1e-16, where the conditional price is the intrinsic value to 1e-7. Uses the OTM leg by default."""
    s, nu, th = p; K = np.atleast_1d(np.asarray(K, float)); a = T / nu
    kap = 1 - th * nu - 0.5 * s**2 * nu; w = np.log(kap) / nu
    g_hi = (a + 40 * np.sqrt(a) + 60) * max(nu, nu / kap)            # past the tails of both the gamma and its e^{(theta+s^2/2)g}-tilted version
    if a > 5:    # nu small: the gamma clock is sharply peaked at T (ln G has sd ~ 1/sqrt(a)); integrate only +-16 sd around it (mass outside < 1e-14, lumped below via gammainc)
        c_hi = np.log(T) - np.log(min(kap, 1.0))        # centre of the tilted clock (mean T/kap) when kap < 1
        g_lo = max(g_lo, float(np.exp(min(np.log(T), c_hi) - 16 / np.sqrt(a)))); g_hi = float(np.exp(max(np.log(T), c_hi) + 16 / np.sqrt(a)))
    edges = np.linspace(np.log(g_lo), np.log(g_hi), panels + 1); mid = 0.5 * (edges[1:] + edges[:-1]); half = 0.5 * (edges[1:] - edges[:-1])
    ls = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel(); ws = (half[:, None] * _GL_W[None, :]).ravel(); g = np.exp(ls)
    logq = np.log(ws) + a * ls - g / nu - gammaln(a) - a * np.log(nu)                                   # log[ weight_i * f(g) * g ]  (ds = d ln g)
    g = np.append(g_lo, g); logq = np.append(np.log(max(gammainc(a, g_lo / nu), 1e-300)), logq)
    gg = g[:, None]; q = np.exp(logq)[:, None]; logFg = w * T + (th + 0.5 * s**2) * gg
    v = s**2 * gg; sd = np.sqrt(v); x = np.log(F / K)[None, :] + logFg
    d1 = (x + 0.5 * v) / sd; d2 = d1 - sd; Fq = F * np.exp(logq[:, None] + logFg)
    call = (Fq * norm.cdf(d1) - q * K[None, :] * norm.cdf(d2)).sum(0)
    put = (q * K[None, :] * norm.cdf(-d2) - Fq * norm.cdf(-d1)).sum(0)
    c = is_call if is_call is not None else (K >= F)
    return df * np.maximum(np.where(np.atleast_1d(c), call, put), 0.0)


def merton_series(p, F, K, T, df, is_call=None):
    """Merton (1976) jump-diffusion price: sum over n jumps of Poisson(lam T; n) * Black price on forward F*m_n with total variance sigma^2 T + n sigj^2,
    m_n = exp(-lam k T + n (muj + sigj^2/2)) (k = E[e^J]-1; the weights times m_n sum to 1, so the forward is F). OTM leg by default, as in cos_price."""
    s, lam, mj, sj = p; K = np.atleast_1d(np.asarray(K, float)); kappa = np.exp(mj + 0.5 * sj**2) - 1
    lt = lam * T; nmax = int(lt + 14 * np.sqrt(lt) + 25); n = np.arange(nmax + 1)[:, None]
    Fn_over_F = np.exp(-lam * kappa * T + n * (mj + 0.5 * sj**2))                       # m_n
    v = s**2 * T + n * sj**2; sd = np.sqrt(v)
    x = np.log(F * Fn_over_F / K[None, :])                                              # ln(Fn/K)
    d1 = (x + 0.5 * v) / sd; d2 = d1 - sd
    w = np.exp(poisson.logpmf(n, lt))                                                   # Poisson weights
    call = (w * (F * Fn_over_F * norm.cdf(d1) - K[None, :] * norm.cdf(d2))).sum(0)
    put = (w * (K[None, :] * norm.cdf(-d2) - F * Fn_over_F * norm.cdf(-d1))).sum(0)
    c = is_call if is_call is not None else (K >= F)
    return df * np.maximum(np.where(np.atleast_1d(c), call, put), 0.0)


def cos_price(model, p, F, K, T, df, is_call=None, N=N_COS):
    """Prices for an array of strikes K (same forward F, maturity T). By default uses the OTM leg (put if K<F else call), which avoids the
    cancellation that hurts deep in-the-money prices. Returns an array of prices (>=0).

    One cosine expansion of the density of Z = ln(F_T/F) on a COMMON interval [a,b] serves every strike; the strike only enters through the
    payoff coefficients (kink at z = -ln(F/K)). That makes the expensive characteristic-function evaluation a length-N vector, not nK x N."""
    K = np.atleast_1d(np.asarray(K, float)); p = tuple(p)
    if model == "merton":
        return merton_series(p, F, K, T, df, is_call)
    if model == "vg":
        return vg_mixture(p, F, K, T, df, is_call)
    c1, c2, c4 = _cumulants(model, T, p)
    # Cross-check implementation only ("vg_cos", "merton_cos", "bs"). Fang-Oosterlee width L sqrt(c2 + sqrt(c4)); for fat-tailed VG it is capped at 10 sd + 0.15, which
    # is accurate only when T/nu is large (otherwise it cuts tail mass: errors of several vol pts) and is why VG production pricing uses vg_mixture instead.
    width = L_TRUNC * np.sqrt(max(c2 + np.sqrt(max(c4, 0.0)), 1e-12))
    if model == "vg_cos":
        width = min(width, 10 * np.sqrt(c2) + 0.15)
    kink = -np.log(F / K)                                       # payoff kink in z
    a = min(c1 - width, kink.min() - 0.02); b = max(c1 + width, kink.max() + 0.02)
    k = np.arange(N); u = k * np.pi / (b - a)
    base = np.real(CF[model](u, T, p) * np.exp(-1j * u * a)); base[0] *= 0.5     # (N,)
    uk = u[None, :]; kk = kink[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        def chi(c, d):
            return (np.cos(uk * (d - a)) * np.exp(d) - np.cos(uk * (c - a)) * np.exp(c) + uk * np.sin(uk * (d - a)) * np.exp(d) - uk * np.sin(uk * (c - a)) * np.exp(c)) / (1 + uk**2)
        def psi(c, d):
            r = (np.sin(uk * (d - a)) - np.sin(uk * (c - a))) / uk
            return np.where(uk == 0, d - c, r)
        Vcall = 2 / (b - a) * (F * chi(kk, b) - K[:, None] * psi(kk, b))
        Vput = 2 / (b - a) * (K[:, None] * psi(a, kk) - F * chi(a, kk))
    call = is_call if is_call is not None else (K >= F)
    V = np.where(np.atleast_1d(call)[:, None], Vcall, Vput)
    return np.maximum(df * (V @ base), 0.0)
