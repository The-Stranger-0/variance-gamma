"""Risk-neutral (Q, calibrated from options, Mar-Sep 2024) vs physical (P, fitted to daily returns 2007-2019) VG moments at common horizons. Descriptive only:
the samples differ in period, P's daily nu absorbs volatility clustering, and no risk-premium interpretation is attempted. P units: daily percent -> annual."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scripts.phase4 import vg_moments

pa = pd.read_csv("results/phase4_daily_params.csv", index_col=0)
p3 = pd.read_csv("results/phase3_params_primary.csv", index_col=0)["vg"]
sP, nP, thP = p3["sigma"] / 100 * np.sqrt(252), p3["nu"] / 252, p3["theta"] / 100 * 252
rows = []
for lab, t in (("1 day", 1 / 252), ("1 month", 1 / 12)):
    sk, ku = vg_moments(sP, nP, thP, t); rows.append(dict(measure="P (2007-19 fit)", horizon=lab, sigma=sP, nu=nP, theta=thP, skewness=sk, excess_kurtosis=ku))
rows.append(dict(measure="Q (median of daily calibrations)", horizon="1 month", sigma=pa.vg_sigma.median(), nu=pa.vg_nu.median(), theta=pa.vg_theta.median(), skewness=pa.vg_skew_1m.median(), excess_kurtosis=pa.vg_exkurt_1m.median()))
out = pd.DataFrame(rows); print(out.round(4).to_string(index=False)); out.to_csv("results/phase4_q_vs_p.csv", index=False)
