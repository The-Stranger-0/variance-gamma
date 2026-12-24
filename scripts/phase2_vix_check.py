"""External validation: compare our 30-day constant-maturity ATM IV with NSE's India VIX (a 30-day vol index built from NIFTY option
prices by the exchange). Not identical constructions (VIX uses a variance-swap-style weighting over strikes, ours is SVI at-the-money),
so expect a level gap and high correlation, not equality. India VIX downloaded via yfinance (^INDIAVIX) into data/raw/indiavix_yf.csv."""
import numpy as np, pandas as pd
cm = pd.read_csv("results/phase2_cm_atm.csv", index_col=0, parse_dates=True)["atm_iv_30d"] * 100
vix = pd.read_csv("data/raw/indiavix_yf.csv", header=[0, 1], index_col=0, parse_dates=True)[("Close", "^INDIAVIX")]
j = pd.concat([cm.rename("ours"), vix.rename("indiavix")], axis=1).dropna()
print(f"n={len(j)} days; correlation of levels {j.corr().iloc[0,1]:.3f}; correlation of daily changes {j.diff().corr().iloc[0,1]:.3f}")
print(f"mean ours {j.ours.mean():.2f}, mean India VIX {j.indiavix.mean():.2f}; mean gap (ours - VIX) {(j.ours-j.indiavix).mean():+.2f} vol pts; RMS gap {np.sqrt(((j.ours-j.indiavix)**2).mean()):.2f}")
print(j["2024-05-29":"2024-06-07"].round(2).to_string())
pd.Series(dict(n=len(j), corr_levels=j.corr().iloc[0, 1], corr_changes=j.diff().corr().iloc[0, 1], mean_ours=j.ours.mean(), mean_vix=j.indiavix.mean(),
               mean_gap=(j.ours - j.indiavix).mean(), rms_gap=np.sqrt(((j.ours - j.indiavix) ** 2).mean()))).to_csv("results/phase2_vix_check.csv", header=["value"])
