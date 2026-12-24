"""Raw SVI (Stochastic Volatility Inspired, Gatheral 2004) for total variance w(k) = sigma_BS^2 * T,
as a function of log-moneyness k = ln(K/F):
    w(k) = a + b * ( rho*(k-m) + sqrt((k-m)^2 + s^2) )
a: overall level, b: wing slope, rho: tilt (skew), m: horizontal shift of the vertex, s: smoothness at the vertex.

Fit is REGULARISED to avoid the degenerate fits seen in the first pass (m and rho stuck on their bounds):
  * residuals are in implied-vol units (vol points), so the loss is what a trader would measure;
  * a penalty on negative Durrleman g(k) over a wide grid [-0.4, 0.4] steers the fit to a non-negative density in the wings;
  * a penalty keeps total variance positive on that grid;
  * a mild ridge pulls the vertex shift m toward 0.
All penalty weights/bounds were chosen after seeing the first-pass fits (documented in docs/phase2_notes.md); they are
modelling choices, not estimated from data.
"""
import numpy as np
from scipy.optimize import least_squares

K_GRID = np.linspace(-0.4, 0.4, 81)
LAM_BUTTERFLY, LAM_POS, LAM_RIDGE_M = 0.05, 1.0, 0.02
BOUNDS_LO = [-1.0, 1e-4, -0.95, -0.2, 0.01]
BOUNDS_HI = [1.0, 1.0, 0.95, 0.2, 0.5]


def svi_w(k, p):
    a, b, rho, m, s = p
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s**2))


def butterfly_g(k, p):
    """Durrleman's g(k); butterfly arbitrage-free iff g>=0 for all k (implied density non-negative).
    Undefined where w<=0, so w is floored at 1e-6 (such points then show up as large negative g)."""
    a, b, rho, m, s = p
    w = np.maximum(svi_w(k, p), 1e-6)
    wp = b * (rho + (k - m) / np.sqrt((k - m) ** 2 + s**2))
    wpp = b * s**2 / ((k - m) ** 2 + s**2) ** 1.5
    return (1 - k * wp / (2 * w)) ** 2 - wp**2 / 4 * (1 / w + 0.25) + wpp / 2


def min_total_variance(p):
    """Closed-form minimum of w(k) over all k: a + b*s*sqrt(1-rho^2). Must be > 0."""
    a, b, rho, m, s = p
    return a + b * s * np.sqrt(1 - rho**2)


DEFAULT_CFG = dict(lam_bfly=LAM_BUTTERFLY, lam_pos=LAM_POS, lam_ridge=LAM_RIDGE_M, s_hi=BOUNDS_HI[4], b_hi=BOUNDS_HI[1], m_hi=BOUNDS_HI[3])


def fit_svi(k, iv, T, regularise=True, cfg=None):
    """Fit one expiry. Returns (params, in-sample rmse in IV units). `cfg` overrides penalty weights / bounds (see DEFAULT_CFG)."""
    c = {**DEFAULT_CFG, **(cfg or {})}
    lo = list(BOUNDS_LO); hi = list(BOUNDS_HI); hi[4] = c["s_hi"]; hi[1] = c["b_hi"]; hi[3] = c["m_hi"]; lo[3] = -c["m_hi"]
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    w = iv**2 * T

    def resid(p):
        r = [np.sqrt(np.maximum(svi_w(k, p), 1e-10) / T) - iv]
        if regularise:
            r.append(c["lam_bfly"] * np.maximum(-butterfly_g(K_GRID, p), 0))
            r.append(c["lam_pos"] * np.maximum(1e-4 - svi_w(K_GRID, p), 0) / 1e-3)
            r.append([c["lam_ridge"] * p[3]])
        return np.concatenate([np.atleast_1d(x) for x in r])

    best = None
    for rho0 in (-0.5, 0.0):
        for s0 in (0.05, 0.2):
            x0 = np.clip([w.min() * 0.7, 0.1, rho0, 0.0, s0], np.array(lo) + 1e-9, np.array(hi) - 1e-9)
            r = least_squares(resid, x0, bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    rmse = float(np.sqrt(np.mean((np.sqrt(np.maximum(svi_w(k, p), 1e-10) / T) - iv) ** 2)))
    return p, rmse


def holdout_rmse(k, iv, T, p_full=None, cfg=None):
    """Hold-out check: refit leaving out every 4th interior strike. Returns (refit error on the held-out points,
    error of the FULL fit on those same points). Comparing like with like: the second number is what in-sample error looks like on
    exactly the points that were held out. Note the cross-strike filter has already removed neighbour-inconsistent quotes, so this
    is an interpolation test on filtered data, not a test of prediction."""
    idx = np.arange(len(k)); hold = (idx % 4 == 2) & (idx > 0) & (idx < len(k) - 1)
    if hold.sum() < 2 or (~hold).sum() < 6:
        return np.nan, np.nan
    p, _ = fit_svi(k[~hold], iv[~hold], T, cfg=cfg)
    err = lambda q: float(np.sqrt(np.mean((np.sqrt(np.maximum(svi_w(k[hold], q), 1e-10) / T) - iv[hold]) ** 2)))
    return err(p), (err(p_full) if p_full is not None else np.nan)
