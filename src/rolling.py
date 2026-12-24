"""Expanding-window, annually refitted out-of-sample scoring. For each test year Y, every model is refitted on all data up to 31 Dec of Y-1
and scores the days of year Y with frozen parameters. This separates 'which shape fits better' from 'the frozen train-period volatility
level was wrong for the test period' (which the single 2019/2020 split mixes together)."""
import numpy as np
from .return_models import MODELS
from .garch import fit_garch, garch_logpdf_all

ORDER = ["gbm", "student", "garch_t", "merton", "vg"]


def score_year(args):
    r_vals, dates, year = args                     # r_vals: np array of returns, dates: DatetimeIndex
    yrs = dates.year
    tr = yrs < year; te = yrs == year
    out = {}
    for m in ["gbm", "student", "merton", "vg"]:
        fit, lpf, _, _ = MODELS[m]
        p = fit(r_vals[tr]); out[m] = lpf(r_vals[te], p)
    gp = fit_garch(r_vals[tr])
    upto = yrs <= year
    lp, _ = garch_logpdf_all(r_vals[upto], gp)
    out["garch_t"] = lp[te[upto]]
    return year, dates[te], out
