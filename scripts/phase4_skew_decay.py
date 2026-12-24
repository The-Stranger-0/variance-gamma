"""How fast does the fixed-moneyness IV skew fall with maturity, in the market and in each fitted model? Per (date, expiry) slice, skew = IV(k=-4%) - IV(k=+4%) (interpolated);
then a log-log regression log(skew) = c - beta log(T) over in-sample slices with positive skew; beta is the decay exponent (market and models). Writes results/phase4_skew_decay.csv."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scripts.phase4 import LAB, ALL

q = pd.read_csv("results/phase4_quotes.csv.gz", parse_dates=["date", "expiry"]); q = q[q.tag == "ins"]
rows = []
for (dt, e), g in q.groupby(["date", "expiry"]):
    g = g.sort_values("k")
    if g.k.min() > -0.04 or g.k.max() < 0.04 or g.days.iloc[0] < 7: continue
    r = dict(T=g.days.iloc[0] / 365, mkt=np.interp(-0.04, g.k, g.mkt_iv) - np.interp(0.04, g.k, g.mkt_iv))
    for m in ALL:
        v = g["iv_" + m].values; r[m] = np.nan if np.isnan(v).any() else np.interp(-0.04, g.k, v) - np.interp(0.04, g.k, v)
    rows.append(r)
s = pd.DataFrame(rows); out = []
for col, lab in [("mkt", "market")] + [(m, LAB[m]) for m in ("vg", "merton", "vg_exp", "merton_exp", "svi")]:
    d = s[(s[col] > 0)].dropna(subset=[col]); b = np.polyfit(np.log(d["T"]), np.log(d[col]), 1)
    out.append(dict(series=lab, slices=len(d), decay_exponent=-b[0], skew_at_30d_volpts=100 * np.exp(b[1]) * (30 / 365) ** b[0]))
out = pd.DataFrame(out); print(out.round(3).to_string(index=False)); out.to_csv("results/phase4_skew_decay.csv", index=False)
