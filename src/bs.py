"""Black-76 pricing (Black-Scholes written on the forward) and implied-vol inversion.

Why forward form: F = S*exp((r-q)T) absorbs the interest rate r and dividend yield q
into one number we can read off the market via put-call parity, so we never have to
guess q. Price of a European option = DF * [F*N(d1) - K*N(d2)] for a call.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

VOL_LO, VOL_HI = 1e-4, 5.0  # search bracket for sigma (0.01% .. 500%)


def black76(F, K, T, sigma, df, is_call):
    """Undiscounted-forward Black price times discount factor df=exp(-rT)."""
    sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    put = call - (F - K)  # put-call parity on forward
    return df * np.where(is_call, call, put)


def implied_vol(price, F, K, T, df, is_call):
    """Brent root-find. Returns (iv, flag). flag: 'ok', 'below_intrinsic', 'above_upper', 'no_root'."""
    intrinsic = df * max((F - K) if is_call else (K - F), 0.0)
    upper = df * (F if is_call else K)
    if not np.isfinite(price) or price <= intrinsic + 1e-12:
        return np.nan, "below_intrinsic"
    if price >= upper:
        return np.nan, "above_upper"
    f = lambda s: black76(F, K, T, s, df, is_call) - price
    try:
        if f(VOL_LO) > 0 or f(VOL_HI) < 0:
            return np.nan, "no_root"
        return brentq(f, VOL_LO, VOL_HI, xtol=1e-10), "ok"
    except ValueError:
        return np.nan, "no_root"
