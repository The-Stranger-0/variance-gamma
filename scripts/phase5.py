"""Phase 5 (the one extension): event study of 30-day constant-maturity ATM IV and skew around scheduled events, Mar-Sep 2024.

Events (trading dates; announcements/results come during market hours, so the event-day close-to-close change captures them):
  RBI policy (MPC) announcements: 2024-04-05, 2024-06-07, 2024-08-08      Union Budget: 2024-07-23      General-election result: 2024-06-04
NOT tested: monthly expiries. The 30-day series only uses slices with >= 7 days to expiry, so the expiring contract has left the series a week before
expiry day; "no expiry effect" would be true by construction (second review). Expiry days are therefore neither events nor excluded from the null.

Method: daily change in 30d ATM IV (vol points) and skew (IV(k=-4%) - IV(k=+4%), vol points). Each event-day change is ranked against two null sets of
NON-event days (no event within +-1 trading day): GLOBAL (all of them) and LOCAL (the +-20 trading days around the event), because the null volatility
is not constant over the sample (sd of daily dIV: 0.47-0.49 vol pts in Apr/Jul vs 1.11-1.37 in May/Aug). Rank p = (1 + #null days with |change| >= |event change|) / (1 + n_null),
exact and distribution-free (no normality assumed; z-scores are shown only as a scale). PRIMARY tests: event-day dIV for the 3 event types (Bonferroni 0.05/3 = 0.017).
The GLOBAL null is the primary (chosen after seeing both sets of p-values, so not pre-specified; it is what the Bonferroni threshold is applied to); the LOCAL null is a regime sensitivity check that cannot reach the threshold with ~36 days. Everything else (skew, VIX, run-up, next-day) is descriptive. With 1-3 events per type this cannot establish a pattern.
"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.clean import load_nifty_close

EVENTS = {"RBI policy": ["2024-04-05", "2024-06-07", "2024-08-08"], "Union Budget": ["2024-07-23"], "Election result": ["2024-06-04"]}
LOCAL_HALF_WINDOW = 20      # trading days either side, for the local null
N_PERM = 10000


def cm_series(sv, col, target_days=30):
    """Constant-maturity value of an SVI-derived column: linear interpolation in days between the two expiries bracketing the target (never extrapolated).
    Returns a DataFrame with the value and the days-to-expiry of the bracketing expiries (to see when the bracket changes between days)."""
    out = {}
    for d, g in sv.groupby("date"):
        g = g.sort_values("days")
        if len(g) >= 2 and g.days.min() <= target_days <= g.days.max():
            lo = g[g.days <= target_days].iloc[-1]; hi = g[g.days >= target_days].iloc[0]
            out[d] = dict(value=float(np.interp(target_days, g.days, g[col])), lo_days=int(lo.days), hi_days=int(hi.days))
    return pd.DataFrame(out).T.astype({"value": float, "lo_days": int, "hi_days": int})


def rank_p(x, null):
    """Exact two-sided rank p-value: (1 + #{null days with |change| >= |x|}) / (1 + n)."""
    null = np.asarray(null, float); null = null[np.isfinite(null)]
    return (1 + np.sum(np.abs(null) >= abs(x))) / (1 + len(null))


def split_event_and_null(days, event_days, near=1):
    """Null = trading days with no event within +-`near` trading days. Raises if an event date is not a trading day in the sample (no silent drops)."""
    pos = {t: i for i, t in enumerate(days)}
    missing = [t for t in event_days if t not in pos]
    if missing: raise ValueError(f"event dates not in sample: {missing}")
    excl = {days[pos[t] + j] for t in event_days for j in range(-near, near + 1) if 0 <= pos[t] + j < len(days)}
    return [t for t in days if t not in excl]


def returns_on_option_dates(levels, option_dates):
    """Log return (percent) between CONSECUTIVE OPTION dates: level at each date over the level at the previous option date. Index levels exist on special Saturday sessions
    that the options file lacks, so differencing the full level series and then picking option dates would give the wrong span on the next Monday."""
    return np.log(levels.reindex(option_dates)).diff() * 100


def permutation_p(event_vals, null_vals, rng, n_perm=N_PERM, per_event_nulls=None):
    """P(mean |change| of n random non-event days >= the events' mean |change|), with the +1 convention (1 + #exceed)/(1 + n_perm). If per_event_nulls is given (a list of arrays,
    one per event) one value is drawn from each event's own (local) null instead. For a SINGLE event use rank_p instead (exact); this is for groups."""
    stat = np.mean(np.abs(event_vals)); n = len(event_vals)
    if per_event_nulls is None: draws = np.array([rng.choice(null_vals, n, replace=False) for _ in range(n_perm)])
    else: draws = np.array([[rng.choice(v) for v in per_event_nulls] for _ in range(n_perm)])
    return (1 + (np.abs(draws).mean(1) >= stat).sum()) / (1 + n_perm)


def local_null(days, null_days, t, half=LOCAL_HALF_WINDOW):
    i = days.index(t); keep = set(days[max(0, i - half): i + half + 1]); return [x for x in null_days if x in keep]


def main():
    pd.set_option("display.width", 250)
    sv = pd.read_csv("results/phase2_svi_params.csv", parse_dates=["date", "expiry"])
    iv = pd.read_csv("results/phase2_cm_atm.csv", index_col=0, parse_dates=True)["atm_iv_30d"] * 100     # Phase 2 series (interpolated in total variance)
    skb = cm_series(sv, "svi_skew"); sk = skb["value"] * 100
    vix = pd.read_csv("data/raw/indiavix_yf.csv", header=[0, 1], index_col=0, parse_dates=True)[("Close", "^INDIAVIX")]
    nifty = load_nifty_close()
    # return between consecutive OPTIONS dates (the options file has no special Saturday sessions, 2 Mar and 18 May 2024; Bloomberg does): level at date t vs level at the previous options date
    ret = returns_on_option_dates(nifty, iv.index)
    d = pd.DataFrame({"iv": iv, "skew": sk, "vix": vix, "ret": ret}).dropna(subset=["iv"]); d["absret"] = d.ret.abs()
    d["d_iv"], d["d_skew"], d["d_vix"] = d["iv"].diff(), d["skew"].diff(), d["vix"].diff()
    days = list(d.index); pos = {t: i for i, t in enumerate(days)}
    ev_days = {k: [pd.Timestamp(x) for x in v] for k, v in EVENTS.items()}
    allev = [t for v in ev_days.values() for t in v]
    null_days = split_event_and_null(days, allev); null = d.loc[null_days].dropna(subset=["d_iv"])
    print(f"sample: {len(d)} trading days ({days[0].date()}..{days[-1].date()}); null days (no event within +-1 day): {len(null)}")
    print(f"null daily change in 30d ATM IV: mean {null.d_iv.mean():+.3f}, sd {null.d_iv.std():.3f} vol pts; skew sd {null.d_skew.std():.3f}; mean |return| {null.absret.mean():.2f}%")
    byn = null.groupby(null.index.month).d_iv.std().round(2); print("null sd of daily dIV by month:", dict(byn))
    c5 = d["iv"].diff(5); c5_null = c5[c5.index.isin(null.index)].dropna()
    rng = np.random.default_rng(0); rows = []
    for kind, ts in ev_days.items():
        for t in ts:
            i = pos[t]; ln = d.loc[local_null(days, null_days, t)].dropna(subset=["d_iv"]); r = dict(kind=kind, date=t.date())
            for rel in (-1, 0, 1): r[f"dIV[{rel:+d}]"] = d.d_iv.iloc[i + rel]
            r["dIV[0] rank p (global null)"] = rank_p(d.d_iv.iloc[i], null.d_iv); r["dIV[0] rank p (local null)"] = rank_p(d.d_iv.iloc[i], ln.d_iv)
            r["n_null_global"], r["n_null_local"] = len(null), len(ln)
            r["dIV[0] z (global sd, scale only)"] = (d.d_iv.iloc[i] - null.d_iv.mean()) / null.d_iv.std(); r["local null sd"] = ln.d_iv.std()
            r["dSkew[0]"] = d.d_skew.iloc[i]; r["dSkew[0] rank p (global)"] = rank_p(d.d_skew.iloc[i], null.d_skew); r["dVIX[0]"] = d.d_vix.iloc[i]
            r["ret on day %"] = d.ret.iloc[i]; r["|ret| pctile among null"] = float((null.absret < d.absret.iloc[i]).mean() * 100)
            r["run-up t-6..t-1"] = d.iv.iloc[i - 1] - d.iv.iloc[i - 6]; r["run-up pctile"] = float((c5_null < c5.iloc[i - 1]).mean() * 100)
            for rel in (-1, 0, 1): r[f"bracket days[{rel:+d}]"] = f"{skb.lo_days.get(days[i + rel], '-')}/{skb.hi_days.get(days[i + rel], '-')}"
            r["IV t-1"] = d.iv.iloc[i - 1]; r["IV t"] = d.iv.iloc[i]; r["IV t+5"] = d.iv.iloc[i + 5] if i + 5 < len(d) else np.nan
            rows.append(r)
    ev = pd.DataFrame(rows); ev.to_csv("results/phase5_events.csv", index=False)
    show = ["kind", "date", "dIV[-1]", "dIV[+0]", "dIV[+1]", "dIV[0] rank p (global null)", "dIV[0] rank p (local null)", "local null sd", "dSkew[0]", "dVIX[0]", "ret on day %", "run-up pctile", "bracket days[-1]", "bracket days[+0]", "bracket days[+1]"]
    print("\n=== per-event table (vol points; rank p = exact two-sided rank against non-event days) ==="); print(ev[show].round(3).to_string(index=False))
    print(f"\n=== group tests on event-day |dIV| (PRIMARY; Bonferroni threshold 0.05/{len(ev_days)} = {0.05/len(ev_days):.4f}) ===")
    g = []
    for kind, ts in ev_days.items():
        x = d.loc[ts, "d_iv"]; n = len(x); stat = x.abs().mean()
        loc = [d.loc[local_null(days, null_days, t)].dropna(subset=["d_iv"]).d_iv.values for t in ts]                  # regime-matched: one draw from each event's own local null
        g.append(dict(kind=kind, n=n, mean_dIV=x.mean(), mean_abs_dIV=stat, global_null_mean_abs=null.d_iv.abs().mean(), p_global=permutation_p(x.values, null.d_iv.values, rng),
                      p_local=permutation_p(x.values, None, rng, per_event_nulls=loc)))
    gs = pd.DataFrame(g)
    for j, (kind, ts) in enumerate(ev_days.items()):
        if len(ts) == 1: gs.loc[j, ["p_global", "p_local"]] = ev.loc[ev.kind == kind, ["dIV[0] rank p (global null)", "dIV[0] rank p (local null)"]].iloc[0].values    # n=1: the exact rank p
    gs["min_attainable_p_local"] = [1 / (1 + len(d.loc[local_null(days, null_days, ts[0])].dropna(subset=["d_iv"]))) if len(ts) == 1 else np.nan for ts in ev_days.values()]
    gs["passes_bonferroni_local"] = gs.p_local < 0.05 / len(ev_days); gs["passes_bonferroni_global"] = gs.p_global < 0.05 / len(ev_days)
    print(gs.round(4).to_string(index=False)); gs.to_csv("results/phase5_groups.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True); rel = np.arange(-5, 6)
    for ax, kind in zip(axs, ["RBI policy", "Union Budget"]):
        for t in ev_days[kind]:
            i = pos[t]; ax.plot(rel, d.iv.iloc[i - 5:i + 6].values - d.iv.iloc[i - 1], alpha=.8, label=str(t.date()))
        ax.axvline(0, color="grey", ls="--"); ax.axhline(0, color="k", lw=.5); ax.set_title(kind); ax.set_xlabel("trading days from event"); ax.legend(fontsize=7)
    axs[0].set_ylabel("30d ATM IV minus its value on day t-1 (vol pts)"); fig.tight_layout(); fig.savefig("figures/p5_event_paths.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.2)); ax.plot(d.index, d.iv, label="30d ATM IV (ours)"); ax.plot(d.vix.dropna().index, d.vix.dropna(), alpha=.6, label="India VIX")
    for kind, col in zip(["RBI policy", "Union Budget", "Election result"], ["tab:red", "tab:green", "tab:purple"]):
        for t in ev_days[kind]: ax.axvline(t, color=col, ls="--", alpha=.8)
        ax.plot([], [], color=col, ls="--", label=kind)
    ax.set_ylabel("vol pts"); ax.legend(fontsize=8); ax.set_title("30-day ATM implied vol and scheduled events, 2024"); fig.tight_layout(); fig.savefig("figures/p5_events_timeline.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
