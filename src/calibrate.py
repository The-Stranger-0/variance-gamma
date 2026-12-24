"""Calibrate option-pricing models to one day's cleaned NIFTY option quotes and evaluate them.

Objective for VG / Merton: vega-weighted price errors, sum_i ((P_model - P_mkt)/vega_i)^2, where vega_i is the Black-Scholes vega at the MARKET implied vol.
To first order (P_model - P_mkt)/vega = (IV_model - IV_mkt), so this is a least-squares fit in implied-vol points without needing a
root-find inside the optimiser. (Unweighted price errors would let expensive near-the-money options dominate and ignore the wings.)
This is only a first-order match to the reported metric (exact IV RMSE); scripts/phase4_exact_iv_check.py measures how much the VG/Merton results change if the exact IV
error is minimised instead. The Black-Scholes benchmarks DO minimise the exact IV error: the minimiser of sum (sigma - IV_i)^2 is the mean market IV (closed form),
so BS per expiry is the best any single-vol-per-expiry model can do on the reported metric (a first version fitted BS on the vega-weighted price error, which
overstated BS's error: 4.22 vs 3.43 vol pts same-day).

Model families per day:
  bs_flat   : one sigma for all expiries (1 parameter)
  bs_exp    : one sigma per expiry (E parameters; the plan's Black-Scholes benchmark)
  vg        : ONE (sigma, nu, theta) shared by all expiries (3 parameters)        <- the headline test of the Levy structure
  merton    : ONE (sigma, lam, muJ, sigJ) shared by all expiries (4 parameters)
  vg_exp / merton_exp : separate parameters per expiry (3E / 4E): flexible 'ceiling' variants, NOT parsimonious.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm
from .pricing import cos_price
from .bs import black76, implied_vol

N_CAL, N_EVAL = 512, 1024     # COS terms. NO LONGER USED by the production models (VG: gamma mixture, Merton: exact series; BS closed form); kept so the signature is unchanged
MODELS = ["bs_flat", "bs_exp", "vg", "merton", "vg_exp", "merton_exp"]
BOUNDS = {"bs": ([0.02], [2.0]),
          "vg": ([0.02, 0.005, -1.5], [1.2, 1.5, 0.6]),
          "merton": ([0.02, 0.01, -0.6, 0.005], [1.2, 30.0, 0.3, 0.8])}
BASE = {"bs": "bs", "vg": "vg", "merton": "merton"}


def bs_vega(F, K, T, iv, df):
    d1 = (np.log(F / K) + 0.5 * iv**2 * T) / (iv * np.sqrt(T))
    return df * F * norm.pdf(d1) * np.sqrt(T)


def group_quotes(g):
    """g: DataFrame of one day's quotes -> {expiry: dict(arrays)}."""
    out = {}
    for e, h in g.groupby("expiry"):
        h = h.sort_values("K")
        out[e] = dict(K=h.K.values, P=h.price.values, F=float(h.F.iloc[0]), T=float(h["T"].iloc[0]), df=float(h.df.iloc[0]),
                      call=(h.cp == "CE").values, iv=h.iv.values)
        out[e]["vega"] = np.maximum(bs_vega(out[e]["F"], out[e]["K"], out[e]["T"], out[e]["iv"], out[e]["df"]), 1e-3)
    return out


def model_prices(model, p, q, N=N_EVAL):
    return cos_price(model, p, q["F"], q["K"], q["T"], q["df"], is_call=q["call"], N=N)


def _valid(model, p):
    if model == "vg":
        s, nu, th = p; return 1 - th * nu - 0.5 * s**2 * nu > 1e-6
    return True


def _resid(model, p, quotes):
    if not _valid(model, p):
        return np.concatenate([np.full(len(q["K"]), 50.0) for q in quotes])        # large penalty outside the model's admissible region
    return np.concatenate([(model_prices(model, p, q, N_CAL) - q["P"]) / q["vega"] for q in quotes])


def _starts(model, atm):
    if model == "bs": return [[atm]]
    if model == "vg": return [[atm, 0.2, -0.2], [0.8 * atm, 1.0, -0.5], [atm, 0.05, -0.05]]
    if model == "merton": return [[0.7 * atm, 2.0, -0.1, 0.1], [0.5 * atm, 8.0, -0.03, 0.05], [0.8 * atm, 0.5, -0.2, 0.15]]


def fit(model, quotes, n_starts=3):
    """Best least-squares fit of `model` to a list of expiry-quote dicts (several starts). Returns (params, rmse in IV units)."""
    x, rmse, _ = fit_full(model, quotes, n_starts)
    return x, rmse


def fit_full(model, quotes, n_starts=3):
    """As `fit` but also returns diagnostics: dict(on_bound=any parameter within 0.1% of its range of a bound, converged=optimiser stopped
    on a tolerance rather than max_nfev). Days failing either are 'degenerate' and are reported separately in phase4."""
    lo, hi = BOUNDS[model]; ivs = np.concatenate([q["iv"] for q in quotes]); atm = float(np.median(ivs))
    if model == "bs":                                   # exact IV-RMSE minimiser for one vol: the mean market IV
        x = np.array([ivs.mean()]); return x, float(np.sqrt(np.mean((ivs - x[0]) ** 2))), dict(on_bound=False, converged=True)
    best = None; last_err = None
    for s0 in _starts(model, atm)[:n_starts]:
        x0 = np.clip(s0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        if not _valid(model, x0): continue
        try:
            r = least_squares(lambda p: _resid(model, p, quotes), x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.05), max_nfev=150)
        except (ValueError, FloatingPointError) as err:           # a start can leave the model's admissible region; others may still work
            last_err = err; continue
        if best is None or r.cost < best.cost: best = r
    if best is None: raise RuntimeError(f"all {n_starts} starts failed for {model}: {last_err!r}")
    n = sum(len(q["K"]) for q in quotes)
    lo, hi = np.array(lo), np.array(hi); tol = 1e-3 * (hi - lo)
    diag = dict(on_bound=bool(np.any(best.x - lo < tol) or np.any(hi - best.x < tol)), converged=bool(best.status > 0))
    return best.x, float(np.sqrt(2 * best.cost / n)), diag


def calibrate_day(args):
    """Fit all model families to one day. args = (date, quotes_df). Returns (date, params dict, linearised fit-objective rmse dict, diagnostics dict)."""
    date, g = args
    qs = group_quotes(g); exps = sorted(qs)
    params, rmse, flags = {}, {}, {}
    p, r = fit("bs", list(qs.values())); params["bs_flat"] = {e: p for e in exps}; rmse["bs_flat"] = r
    params["bs_exp"] = {}
    for e in exps: params["bs_exp"][e] = fit("bs", [qs[e]])[0]
    for m in ("vg", "merton"):
        p, r, dg = fit_full(m, list(qs.values())); params[m] = {e: p for e in exps}; rmse[m] = r; flags[m] = dg
        fe = {e: fit_full(m, [qs[e]], n_starts=2) for e in exps}
        params[m + "_exp"] = {e: v[0] for e, v in fe.items()}
        flags[m + "_exp"] = dict(on_bound=any(v[2]["on_bound"] for v in fe.values()), converged=all(v[2]["converged"] for v in fe.values()))
    return date, params, rmse, flags


def price_with(model_name, params_by_exp, qs):
    """Model prices for each expiry in `qs` using calibrated params (same expiry key). Only expiries present in params are priced."""
    base = BASE[model_name.split("_")[0]]
    return {e: model_prices(base, params_by_exp[e], q) for e, q in qs.items() if e in params_by_exp}


def to_iv(prices, q):
    out = np.full(len(prices), np.nan)
    for i, (pr, K, c) in enumerate(zip(prices, q["K"], q["call"])):
        out[i] = implied_vol(pr, q["F"], K, q["T"], q["df"], bool(c))[0]
    return out


def evaluate_day(args):
    """Per-quote model errors for one day. args = (date, g_day, params_day, g_next, svi_day).
    In-sample = params calibrated on `date`, priced on `date`. Out-of-sample = same params priced on the NEXT trading day's quotes of the same
    expiries (forward F, maturity T and discount factor of the next day are observed market inputs; only model parameters are carried over).
    svi_day: {expiry: ((a,b,rho,m,s), T_day)}: the SVI smile fitted on `date` (Phase 2). Read at each quote's log-moneyness k and converted to an IMPLIED VOL with
    the maturity of the day the smile was fitted (sticky-moneyness: yesterday's vol-by-moneyness). In-sample that is the same-day fit (an in-sample ceiling, not a forecast);
    on the next day it is the persistence benchmark. (Converting with the NEW maturity instead would hold total variance fixed and bias every IV up; fixed after review.)"""
    from .svi import svi_w
    date, g, params, gn, svi = args
    rows = []
    def block(gx, tag):
        qs = group_quotes(gx)
        for e, q in qs.items():
            if tag == "oos" and e not in params["bs_exp"]: continue
            n = len(q["K"]); k = np.log(q["K"] / q["F"])
            rec = dict(tag=tag, date=gx["date"].iloc[0], expiry=e, K=q["K"], k=k, days=round(q["T"] * 365), cp=np.where(q["call"], "CE", "PE"),
                       mkt_price=q["P"], mkt_iv=q["iv"], vega=q["vega"], gap=np.full(n, (gx["date"].iloc[0] - date).days), pdate=np.full(n, np.datetime64(date)))
            for m in MODELS:
                pr = price_with(m, params[m], {e: q})[e]
                rec["p_" + m] = pr; rec["iv_" + m] = to_iv(pr, q)
            if e in svi:
                sp, t_fit = svi[e]
                iv = np.sqrt(np.maximum(svi_w(k, sp), 0) / t_fit); rec["iv_svi"] = iv
                rec["p_svi"] = np.array([black76(q["F"], K, q["T"], s, q["df"], c) for K, s, c in zip(q["K"], iv, q["call"])])
            else:
                rec["iv_svi"] = np.full(n, np.nan); rec["p_svi"] = np.full(n, np.nan)
            rows.append(rec)
    block(g, "ins")
    if gn is not None: block(gn, "oos")
    return rows
