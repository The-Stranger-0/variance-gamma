"""Price RMSE (INR) by moneyness and by days-to-expiry bucket, in-sample and next day (the plan asks for price error by moneyness/expiry; phase4.py buckets only the IV error).
Reads results/phase4_quotes.csv.gz (written by phase4.py). Writes results/phase4_price_by_moneyness_{ins,oos}.csv and ..._by_expiry_{ins,oos}.csv."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scripts.phase4 import LAB, ALL, KB, DB

q = pd.read_csv("results/phase4_quotes.csv.gz", parse_dates=["date", "expiry"]); pd.set_option("display.width", 250)
for tag in ("ins", "oos"):
    d = q[q.tag == tag]; d = d[d[["iv_" + m for m in ALL]].notna().all(axis=1)].copy()
    for key, bins, name in (("k", KB, "moneyness"), ("days", DB, "expiry")):
        d["bucket"] = pd.cut(d[key], bins)
        t = pd.DataFrame({LAB[m]: d.groupby("bucket", observed=True).apply(lambda g: np.sqrt(((g["p_" + m] - g.mkt_price) ** 2).mean()), include_groups=False) for m in ALL}).assign(n=d.groupby("bucket", observed=True).size())
        t.to_csv(f"results/phase4_price_by_{name}_{tag}.csv"); print(f"--- price RMSE (INR) by {name}, {tag} ---"); print(t.round(1).to_string())
