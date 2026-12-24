"""Fit SVI to every (date, expiry) slice, check static arbitrage honestly, build constant-maturity ATM series."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .svi import svi_w, butterfly_g, fit_svi, holdout_rmse, min_total_variance

PCOLS = ["a", "b", "rho", "m", "s"]
MIN_QUOTES, MIN_K_SPAN, MIN_DAYS = 8, 0.04, 7
# Per-slice quality gate (added AFTER review found a corrupt 14-quote slice that passed every filter; thresholds are judgement:
# RMSE > 1 vol pt (>5x the median; a 0.6 cut wrongly removed well-fitted 70-quote slices because RMSE rises with n), and a fitted skew that disagrees with the market skew by >1 vol point is treated as a failed fit)
GATE_RMSE, GATE_SKEW = 0.01, 0.01


def _fit_slice(args):
    ((d, e), g), cfg = args
    g = g.sort_values("k")
    k, iv, T = g.k.values, g.iv.values, float(g["T"].iloc[0])
    p, rmse = fit_svi(k, iv, T, cfg=cfg)
    ho, ho_full = holdout_rmse(k, iv, T, p_full=p, cfg=cfg)
    kd = np.linspace(k.min(), k.max(), 201)
    row = dict(date=d, expiry=e, T=T, days=int(g.days.iloc[0]), F=float(g.F.iloc[0]), n=len(g), kmin=k.min(), kmax=k.max(),
               rmse_iv=rmse, holdout_rmse_iv=ho, holdout_fullfit_rmse_iv=ho_full, **dict(zip(PCOLS, p)), min_w=min_total_variance(p),
               atm_iv=float(np.sqrt(max(svi_w(0.0, p), 0) / T)),
               # butterfly check reported on several k-ranges: the answer depends on the range, so show all of them
               bfly_data=bool((butterfly_g(kd, p) < -1e-8).any()),
               bfly_15=bool((butterfly_g(np.linspace(-.15, .15, 301), p) < -1e-8).any()),
               bfly_30=bool((butterfly_g(np.linspace(-.3, .3, 601), p) < -1e-8).any()))
    # market skew straight from quotes (reproducible): linear interpolation of market IV at k=-4% and +4%
    row["mkt_skew"] = float(np.interp(-0.04, k, iv) - np.interp(0.04, k, iv)) if k.min() <= -0.04 and k.max() >= 0.04 else np.nan
    row["svi_skew"] = float(np.sqrt(max(svi_w(-0.04, p), 0) / T) - np.sqrt(max(svi_w(0.04, p), 0) / T))
    return row


def fit_surface(o, processes=12, cfg=None):
    """Returns (svi table, eligibility report). Slices need >= 8 quotes, k-span >= 4%, >= 7 days to expiry; fitted slices that fail the
    quality gate (RMSE > 1.0 vol pt, or fitted skew off the market skew by > 1 vol pt) are flagged in column `gated`; callers use
    `keep(sv)` to drop them. The full table is returned so gated slices stay visible."""
    groups = [(key, g) for key, g in o.groupby(["date", "expiry"])]
    ok = [(key, g) for key, g in groups if len(g) >= MIN_QUOTES and g.k.max() - g.k.min() >= MIN_K_SPAN and g.days.iloc[0] >= MIN_DAYS]
    elig = pd.DataFrame([("(date, expiry) slices with any clean quote", len(groups)),
                         (f"dropped: <{MIN_QUOTES} quotes, k-span <{MIN_K_SPAN} or <{MIN_DAYS} days", len(groups) - len(ok)),
                         ("slices fitted with SVI", len(ok))], columns=["step", "slices"])
    with ProcessPoolExecutor(processes) as ex:
        rows = list(ex.map(_fit_slice, [(x, cfg) for x in ok], chunksize=4))
    sv = pd.DataFrame(rows)
    sv["gated"] = (sv.rmse_iv > GATE_RMSE) | ((sv.svi_skew - sv.mkt_skew).abs() > GATE_SKEW)
    elig.loc[len(elig)] = ("dropped by quality gate (RMSE > 1.0 vol pt or fitted skew off market skew by > 1 vol pt)", int(sv.gated.sum()))
    elig.loc[len(elig)] = ("slices kept", int((~sv.gated).sum()))
    return sv, elig


def keep(sv):
    return sv[~sv.gated].reset_index(drop=True)


def calendar_check(sv, rel_tol=0.005):
    """Calendar arbitrage: total variance must not fall with maturity at fixed log-moneyness.
    Tested ONLY on k where both adjacent expiries have quotes (no extrapolation). A violation = fall of more than rel_tol of
    the shorter slice's total variance. Returns per-pair table with magnitude (as fraction of w) and flags."""
    out = []
    for d, g in sv.sort_values("T").groupby("date"):
        r = g.to_dict("records")
        for s1, s2 in zip(r[:-1], r[1:]):
            lo, hi = max(s1["kmin"], s2["kmin"]), min(s1["kmax"], s2["kmax"])
            if hi - lo < 0.02: continue
            ks = np.linspace(lo, hi, 41)
            w1 = svi_w(ks, [s1[c] for c in PCOLS]); w2 = svi_w(ks, [s2[c] for c in PCOLS])
            rel = (w2 - w1) / w1
            out.append(dict(date=d, e1=s1["expiry"], e2=s2["expiry"], worst_rel=float(rel.min()), viol=bool(rel.min() < -rel_tol),
                            viol_strict=bool(((w2 - w1) < -1e-7).any())))
    return pd.DataFrame(out)


def constant_maturity_atm(sv, target_days):
    """ATM IV at a fixed maturity per date: linear interpolation of SVI ATM total variance w(0) in T between the two
    expiries bracketing the target (NaN if not bracketed). Removes the jump you get when 'nearest expiry' rolls."""
    res = {}
    for d, g in sv.groupby("date"):
        g = g.sort_values("T"); T = g["T"].values; w0 = np.array([svi_w(0.0, r[PCOLS].values.astype(float)) for _, r in g.iterrows()])
        t = target_days / 365.0
        if len(T) >= 2 and T.min() <= t <= T.max():
            res[d] = float(np.sqrt(max(np.interp(t, T, w0), 0) / t))
    return pd.Series(res, name=f"atm_iv_{target_days}d")
