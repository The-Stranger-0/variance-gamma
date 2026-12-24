"""Build a clean implied-vol dataset from raw NIFTY bhavcopy options + index close + risk-free proxy.
Every filter is counted in `report` so we can say exactly how many quotes were removed and why.

Documented choices (see docs/phase2_notes.md):
  * price = ClsPric (the bhavcopy has no bid/ask). It equals the exchange settlement price in ~80% of traded rows;
    the mismatches are illiquid rows that the volume filter mostly removes.
  * volume (TtlTradgVol) is in contracts (1 lot = 25 units in 2024).
  * T = calendar days / 365, close of trade date to expiry date (both treated as 15:30 IST).
  * r = 2y G-sec yield (GTINR2Y), treated as continuously compounded, forward-filled over missing days.
    r only enters through the discount factor because the forward is read off put-call parity.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .bs import implied_vol

ROOT = Path(__file__).resolve().parents[1]
BBG = ROOT / "Market Crash Modeling - Alternative Data/Alternative Data/Dataset/Bloomberg"

PARAMS = dict(min_volume=50, min_oi=1, min_price=1.0, min_days=3, max_abs_k=0.12,
              parity_tol=0.002, min_pairs=3, cross_tol=0.5, cross_rel=0.02)


def load_raw():
    p = ROOT / "data/raw"
    o = pd.read_csv(p / "nifty_options.csv.gz") if (p / "nifty_options.csv.gz").exists() else pd.read_parquet(p / "nifty_options.parquet")     # csv.gz (what download_bhavcopy writes) wins over any stale parquet
    o["TradDt"] = pd.to_datetime(o.TradDt); o["XpryDt"] = pd.to_datetime(o.XpryDt)
    return o, load_gsec2y()


def _bbg_series(raw_name, bbg_file, key):
    """Series from data/raw/<raw_name> (a 1-column CSV: date,value) if present, else extracted from the Bloomberg export folder and cached there.
    The Bloomberg data is licensed, so the cached CSVs are git-ignored; see data/README.md for how to supply them."""
    cache = ROOT / "data/raw" / raw_name
    if cache.exists(): return pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0].dropna()
    src = BBG / bbg_file
    if not src.exists(): raise FileNotFoundError(f"Need {cache} (see data/README.md) or the Bloomberg export at {src}")
    d = pd.read_csv(src, header=[0, 1], index_col=0, parse_dates=True); s = d[key].dropna().rename("value")
    s.to_csv(cache, header=True); return s


def load_gsec2y():
    """2-year India G-sec yield as a decimal (risk-free proxy; Bloomberg GTINR2Y)."""
    return _bbg_series("gsec2y_px_last.csv", "bonds_emerging_2y.csv", ("GTINR2Y Govt", "PX_LAST")) / 100.0


def load_nifty_close():
    """NIFTY 50 index close (Bloomberg NIFTY Index PX_LAST), daily since 2007; includes the special Saturday sessions."""
    return _bbg_series("nifty_px_last.csv", "equity_emerging.csv", ("NIFTY Index", "PX_LAST"))


def cross_strike_flags(df, tol, rel_tol=0.0):
    """Flag quotes that break static no-arbitrage across strikes, within each (date, expiry, call/put) group.
    Calls must be non-increasing in K, puts non-decreasing; both must be convex in K (no negative butterfly).
    `df` needs columns date, expiry, cp, K, price. Returns boolean Series (True = violates), same index as df."""
    bad = pd.Series(False, index=df.index)
    for _, g in df.sort_values("K").groupby(["date", "expiry", "cp"]):
        if len(g) < 2: continue
        K, P = g.K.values, g.price.values
        v = np.zeros(len(g), bool)
        d = np.diff(P)
        if g.cp.iloc[0] == "CE": v[1:] |= d > tol + rel_tol * P[1:]          # call rose as strike rose
        else: v[1:] |= d < -(tol + rel_tol * P[1:])      # put fell as strike rose
        if len(g) >= 3:
            w = (K[2:] - K[1:-1]) / (K[2:] - K[:-2])        # weight on left neighbour
            v[1:-1] |= P[1:-1] > w * P[:-2] + (1 - w) * P[2:] + tol + rel_tol * P[1:-1]   # above the chord => not convex
        bad.loc[g.index] = v
    return bad


def estimate_forward(o, parity_tol, min_pairs):
    """Forward F per (date, expiry) from put-call parity F_K = K + (C-P)/df, median over strikes with both legs
    within 4% of spot. Pairs whose F_K is more than parity_tol (relative) from that median are discarded and the
    median is recomputed. Returns (fwd table, set of discarded (date,expiry,K) keys)."""
    pv = o.pivot_table(index=["date", "expiry", "K"], columns="cp", values="price").dropna()
    pv = pv.join(o.groupby(["date", "expiry", "K"])[["df", "spot"]].first()).reset_index()
    pv["F_k"] = pv.K + (pv.CE - pv.PE) / pv.df
    pv = pv[(np.log(pv.K / pv.spot)).abs() < 0.04]
    med = pv.groupby(["date", "expiry"]).F_k.transform("median")
    pv["bad"] = (pv.F_k - med).abs() / med > parity_tol
    good = pv[~pv.bad]
    fwd = good.groupby(["date", "expiry"]).F_k.agg(["median", "count"]).rename(columns={"median": "F", "count": "n_pairs"})
    fwd = fwd[fwd.n_pairs >= min_pairs]
    bad_keys = set(map(tuple, pv.loc[pv.bad, ["date", "expiry", "K"]].values))
    return fwd, bad_keys


def build(params=None):
    p = {**PARAMS, **(params or {})}
    o, r = load_raw()
    rep = []
    def log(step, df, n_before):
        rep.append((step, n_before - len(df), len(df))); return df
    o = o.rename(columns={"TradDt": "date", "XpryDt": "expiry", "StrkPric": "K", "OptnTp": "cp",
                          "TtlTradgVol": "vol", "OpnIntrst": "oi", "UndrlygPric": "spot"})
    rep.append(("raw rows", 0, len(o)))
    o["days"] = (o.expiry - o.date).dt.days
    o["T"] = o.days / 365.0
    o["r"] = r.reindex(o.date.unique()).ffill().reindex(o.date).values
    o["df"] = np.exp(-o.r * o["T"])
    o["price"] = o.ClsPric

    n = len(o); o = o[o.days >= p["min_days"]]; o = log(f"time to expiry < {p['min_days']} days", o, n)
    n = len(o); o = o[(o.vol >= p["min_volume"])]; o = log(f"volume < {p['min_volume']} contracts (stale/untraded)", o, n)
    n = len(o); o = o[o.oi >= p["min_oi"]]; o = log("zero open interest", o, n)
    n = len(o); o = o[o.price >= p["min_price"]]; o = log(f"price < {p['min_price']} (tick-size noise)", o, n)

    fwd, bad_keys = estimate_forward(o, p["parity_tol"], p["min_pairs"])
    n = len(o)
    o = o[[(a, b, c) not in bad_keys for a, b, c in zip(o.date, o.expiry, o.K)]]
    o = log(f"put-call parity outlier strike (F_K off median by > {p['parity_tol']:.1%})", o, n)
    o = o.join(fwd, on=["date", "expiry"])
    n = len(o); o = o[o.n_pairs.notna()]; o = log(f"no forward (< {p['min_pairs']} clean call/put pairs near ATM)", o, n)
    o["k"] = np.log(o.K / o.F)
    n = len(o); o = o[o.k.abs() <= p["max_abs_k"]]; o = log(f"|ln(K/F)| > {p['max_abs_k']}", o, n)

    otm = ((o.cp == "PE") & (o.K < o.F)) | ((o.cp == "CE") & (o.K >= o.F))
    n = len(o); o = o[otm]; o = log("in-the-money leg (design choice: keep OTM leg only; not a quality filter)", o, n)

    # Cross-strike checks on the legs we actually use. (Run on ITM legs they flag ~27% of quotes: ITM closes are last-trade
    # prices a few rupees off each other, which is irrelevant for IV because ITM vega is tiny. See docs/phase2_notes.md.)
    n = len(o)
    for _ in range(5):                                   # repeat until nothing more is flagged (removing a quote can expose another)
        bad = cross_strike_flags(o, p["cross_tol"], p["cross_rel"])
        if not bad.any(): break
        o = o[~bad]
    o = log("cross-strike static-arbitrage violation on OTM legs (monotonic / convex in K; iterated; a monotonic break removes the higher-strike quote)", o, n)

    res = [implied_vol(pr, F, K, T, df, cp == "CE") for pr, F, K, T, df, cp in zip(o.price, o.F, o.K, o["T"], o.df, o.cp)]
    o["iv"] = [x[0] for x in res]; o["iv_flag"] = [x[1] for x in res]
    n = len(o); o = o[o.iv_flag == "ok"]; o = log("Brent failed / price outside no-arbitrage bounds", o, n)
    o["w"] = o.iv**2 * o["T"]
    return o.reset_index(drop=True), pd.DataFrame(rep, columns=["step", "removed", "remaining"]), fwd
