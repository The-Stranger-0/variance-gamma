"""Phase 4: does VG price NIFTY options better than Black-Scholes? Calibrate each day, then price the SAME day (in-sample) and the NEXT day (out-of-sample)."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')   # 18 worker processes x many BLAS threads exhausted memory (OpenBLAS alloc failures)
import sys, pickle, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from concurrent.futures import ProcessPoolExecutor
from src.clean import build
from src.calibrate import calibrate_day, evaluate_day, MODELS
from src.svi import svi_w

LAB = {"bs_flat": "BS flat (1 param)", "bs_exp": "BS per expiry (E)", "vg": "VG shared (3)", "merton": "Merton shared (4)",
       "vg_exp": "VG per expiry (3E)", "merton_exp": "Merton per expiry (4E)", "svi": "SVI smile (5E): same-day fit in-sample / prior-day fit OOS"}
ALL = MODELS + ["svi"]
KB = [-0.12, -0.06, -0.02, 0.02, 0.06, 0.12]; DB = [6, 14, 30, 60, 400]


def load_universe():
    o, _, _ = build()
    sv = pd.read_csv("results/phase2_svi_params.csv", parse_dates=["date", "expiry"])      # slices that passed the Phase 2 quality gate
    o = o.merge(sv[["date", "expiry"]], on=["date", "expiry"])
    return o, sv


def stage_calibrate(o):
    days = sorted(o.date.unique()); t = time.time()
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(calibrate_day, [(d, o[o.date == d]) for d in days], chunksize=1))
    pickle.dump(res, open("results/phase4_params.pkl", "wb")); print(f"calibrated {len(days)} days in {time.time()-t:.0f}s", flush=True)
    return {d: (p, r, f) for d, p, r, f in res}


def stage_evaluate(o, sv, cal):
    days = sorted(o.date.unique()); jobs = []
    sv_by = {d: {e: (g[["a", "b", "rho", "m", "s"]].iloc[0].values.astype(float), float(g["T"].iloc[0])) for e, g in sg.groupby("expiry")} for d, sg in sv.groupby("date")}
    for i, d in enumerate(days):
        gn = o[o.date == days[i + 1]] if i + 1 < len(days) else None
        params = cal[d][0]
        jobs.append((d, o[o.date == d], params, gn, sv_by.get(d, {})))
    with ProcessPoolExecutor(14) as ex:
        out = list(ex.map(evaluate_day, jobs, chunksize=1))
    recs = []
    for day_rows in out:
        for r in day_rows:
            n = len(r["K"]); base = {k: v for k, v in r.items() if isinstance(v, np.ndarray)}
            df = pd.DataFrame(base); df["tag"] = r["tag"]; df["date"] = r["date"]; df["expiry"] = r["expiry"]; df["days"] = r["days"]; recs.append(df)
    q = pd.concat(recs, ignore_index=True); q.to_csv("results/phase4_quotes.csv.gz", index=False); return q


def metrics(q):
    """IV RMSE (vol pts) and price RMSE (INR) per model on the COMMON sample where every model gives a valid IV."""
    out = []
    for tag in ("ins", "oos"):
        d = q[q.tag == tag]; ok = d[["iv_" + m for m in ALL]].notna().all(axis=1) & d["mkt_iv"].notna(); dd = d[ok]
        for m in ALL:
            e = (dd["iv_" + m] - dd.mkt_iv) * 100; pe = dd["p_" + m] - dd.mkt_price
            out.append(dict(tag=tag, model=LAB[m], n=len(dd), n_all=len(d), IV_RMSE=np.sqrt((e**2).mean()), IV_bias=e.mean(), IV_MAE=e.abs().mean(), price_RMSE=np.sqrt((pe**2).mean())))
    return pd.DataFrame(out)


def bucketed(q, tag, key, bins):
    d = q[q.tag == tag]; ok = d[["iv_" + m for m in ALL]].notna().all(axis=1); d = d[ok].copy()
    d["bucket"] = pd.cut(d[key], bins)
    return pd.DataFrame({LAB[m]: d.groupby("bucket", observed=True).apply(lambda g: np.sqrt((((g["iv_" + m] - g.mkt_iv) * 100) ** 2).mean()), include_groups=False) for m in ALL}).assign(n=d.groupby("bucket", observed=True).size())


def skew_table(q):
    rows = []
    for (tag, dt, e), g in q.groupby(["tag", "date", "expiry"]):
        g = g.sort_values("k")
        if g.k.min() > -0.04 or g.k.max() < 0.04 or g.days.iloc[0] < 7: continue
        r = dict(tag=tag, date=dt, expiry=e, days=g.days.iloc[0], mkt=np.interp(-0.04, g.k, g.mkt_iv) - np.interp(0.04, g.k, g.mkt_iv))
        for m in ALL:
            v = g["iv_" + m].values
            if np.isnan(v).any(): r[m] = np.nan; continue
            r[m] = np.interp(-0.04, g.k, v) - np.interp(0.04, g.k, v)
        rows.append(r)
    s = pd.DataFrame(rows)
    out = []
    for tag in ("ins", "oos"):
        for lab, lo, hi in [("all", 0, 1000), ("6-14d", 6, 14), ("14-30d", 14, 30), ("30-60d", 30, 60), ("60d+", 60, 1000)]:
            d = s[(s.tag == tag) & (s.days > lo) & (s.days <= hi)].dropna()
            for m in ALL:
                e = (d[m] - d.mkt) * 100
                out.append(dict(tag=tag, tenor=lab, model=LAB[m], slices=len(d), mkt_skew=d.mkt.mean() * 100, model_skew=d[m].mean() * 100, bias=e.mean(), RMSE=np.sqrt((e**2).mean())))
    return pd.DataFrame(out)


def paired(q, tag, a, b, days_filter=None):
    """Mean difference in per-day mean squared IV error (a minus b); negative = a better. HAC t over days."""
    d = q[q.tag == tag]; ok = d[["iv_" + m for m in ALL]].notna().all(axis=1); d = d[ok]
    if days_filter is not None: d = d[d.date.isin(days_filter)]
    pa = d.groupby("date").apply(lambda g: (((g["iv_" + a] - g.mkt_iv) * 100) ** 2).mean(), include_groups=False)
    pb = d.groupby("date").apply(lambda g: (((g["iv_" + b] - g.mkt_iv) * 100) ** 2).mean(), include_groups=False)
    x = (pa - pb).values
    o = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds=dict(maxlags=5))
    return dict(tag=tag, a=LAB[a], b=LAB[b], days=len(x), mean_MSE_diff=x.mean(), HAC_t=float(o.tvalues[0]), share_days_a_better=float((x < 0).mean()))


def holm_adjust(p):
    """Holm step-down adjusted p-values (same order as the input): sort ascending, multiply the i-th smallest by (m - i), enforce monotonicity with a running maximum, cap at 1."""
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m)
    adj[order] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[order])); return adj


def vg_moments(sig, nu, th, t):
    """Skewness and excess kurtosis of a VG increment over horizon t (years): kappa3/var^1.5 and kappa4/var^2."""
    var = (sig**2 + th**2 * nu) * t
    return t * (2 * th**3 * nu**2 + 3 * sig**2 * th * nu) / var**1.5, t * (3 * sig**4 * nu + 12 * th**2 * sig**2 * nu**2 + 6 * th**4 * nu**3) / var**2


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    o, sv = load_universe(); print(f"universe: {len(o)} quotes, {o.date.nunique()} days, {o.groupby('date').expiry.nunique().mean():.1f} expiries/day")
    cal = stage_calibrate(o)
    q = stage_evaluate(o, sv, cal)

    # ---- degenerate calibrations: shared VG / Merton on a bound or stopped at max_nfev
    flags = pd.DataFrame({d: {f"{m}_{k}": v for m in ("vg", "merton", "vg_exp", "merton_exp") for k, v in f[m].items()} for d, (_, _, f) in cal.items()}).T
    flags["bad_shared"] = flags.vg_on_bound | flags.merton_on_bound | ~flags.vg_converged | ~flags.merton_converged
    flags.to_csv("results/phase4_calibration_flags.csv")
    print(f"\n=== degenerate calibrations (on a bound, or max_nfev reached) ===\nVG shared: on bound {flags.vg_on_bound.mean():.1%}, not converged {(~flags.vg_converged).mean():.1%}; "
          f"Merton shared: on bound {flags.merton_on_bound.mean():.1%}, not converged {(~flags.merton_converged).mean():.1%}; either: {flags.bad_shared.mean():.1%} of days ({int(flags.bad_shared.sum())})")
    print(f"per-expiry variants (any expiry on a bound / not converged): VG {flags.vg_exp_on_bound.mean():.1%}/{(~flags.vg_exp_converged).mean():.1%}, Merton {flags.merton_exp_on_bound.mean():.1%}/{(~flags.merton_exp_converged).mean():.1%}")
    bad = set(flags.index[flags.bad_shared]); qc = q[~q.pdate.isin(bad)]
    bd = sorted(bad); span = f"{bd[0].date()}..{bd[-1].date()}"; nspan = int(((flags.index >= bd[0]) & (flags.index <= bd[-1])).sum())
    CALM = f"calm regime (excl. {len(bad)} flagged days, all within {span}: {len(bad)} of the {nspan} days in that span)"
    print(f"flagged days lie in {span}: this is the pre-election run-up, so excluding them is a REGIME SELECTION (calm-regime result), not a robustness check")

    print("\n=== overall errors (common sample where all models invert) ==="); m = metrics(q); print(m.round(3).to_string(index=False)); m.to_csv("results/phase4_metrics.csv", index=False)
    print(f"\n=== same, CALM REGIME ONLY: {CALM} ==="); mc = metrics(qc); print(mc.round(3).to_string(index=False)); mc.to_csv("results/phase4_metrics_calm_regime.csv", index=False)
    for tag in ("ins", "oos"):
        print(f"\n--- IV RMSE (vol pts) by moneyness k=ln(K/F), {tag} ---"); t = bucketed(q, tag, "k", KB); print(t.round(3).to_string()); t.to_csv(f"results/phase4_by_moneyness_{tag}.csv")
        print(f"--- IV RMSE (vol pts) by days to expiry, {tag} ---"); t = bucketed(q, tag, "days", DB); print(t.round(3).to_string()); t.to_csv(f"results/phase4_by_expiry_{tag}.csv")
    print("\n--- OOS IV RMSE (vol pts) by calendar gap between calibration day and test day (1 = consecutive days, 2-4 = weekend/holiday) ---")
    tg = bucketed(q, "oos", "gap", [0, 1, 4]); print(tg.round(3).to_string()); tg.to_csv("results/phase4_oos_by_gap.csv")
    print("\n=== skew reproduction: IV(k=-4%) - IV(k=+4%) per slice, vol pts, by tenor (pooling tenors hides the term-structure failure) ==="); sk = skew_table(q)
    print(sk.round(3).to_string(index=False)); sk.to_csv("results/phase4_skew.csv", index=False)
    print("\n=== paired comparisons of per-day mean squared IV error (negative = first model better), HAC t over days ===")
    event = [pd.Timestamp(x) for x in ["2024-05-29", "2024-05-30", "2024-05-31", "2024-06-03", "2024-06-04", "2024-06-05", "2024-06-06", "2024-06-07"]]
    pairs = [("vg", "bs_exp"), ("vg", "bs_flat"), ("vg", "merton"), ("vg", "svi"), ("merton", "svi"), ("vg_exp", "bs_exp"), ("vg_exp", "merton_exp"), ("vg_exp", "svi"), ("merton_exp", "svi")]
    rows = []
    for tag in ("ins", "oos"):
        for a, b in pairs:
            rows.append(paired(q, tag, a, b))
            r = paired(q, tag, a, b, event); r.update(tag=tag + " (election window, DESCRIPTIVE: 8 days)", HAC_t=np.nan); rows.append(r)
            r = paired(qc, tag, a, b); r.update(tag=tag + " (calm regime: excl. flagged days)"); rows.append(r)
    pr = pd.DataFrame(rows)
    # Holm step-down adjustment of two-sided normal p-values over the 18 ALL-DAYS rows (the family; the calm-regime and election-window rows are outside it), because with that many tests raw t's overstate evidence
    from scipy.stats import norm
    # the Holm family = ALL-DAYS rows only: the calm-regime rows re-test the same hypotheses on an ex-post selected sample (they get a raw p only, not counted in the family)
    pr["family"] = ~pr.tag.str.contains("window|calm"); pr["p_raw"] = 2 * norm.sf(pr.HAC_t.abs())
    ok = pr.HAC_t.notna() & pr.family; pv = 2 * norm.sf(pr.loc[ok, "HAC_t"].abs()); m_ = len(pv); adj = holm_adjust(pv); pr.loc[ok, "p_holm"] = adj
    print(pr.round(4).to_string(index=False)); pr.to_csv("results/phase4_paired.csv", index=False); print(f"Holm adjustment over the {m_} all-days tests: {int((adj < 0.05).sum())} remain significant at 5%; non-significant: ", pr.loc[ok & (pr.p_holm >= 0.05), ["tag", "a", "b"]].values.tolist())
    # ---- parameters, P vs Q at a common horizon
    recs = []
    for d, (pp, r, f) in cal.items():
        e0 = sorted(pp["vg"])[0]; v = pp["vg"][e0]; mm = pp["merton"][e0]
        sk1, ku1 = vg_moments(v[0], v[1], v[2], 1 / 12)
        recs.append(dict(date=d, vg_sigma=v[0], vg_nu=v[1], vg_theta=v[2], vg_skew_1m=sk1, vg_exkurt_1m=ku1, mer_sigma=mm[0], mer_lam=mm[1], mer_muj=mm[2], mer_sigj=mm[3],
                         **{("fit_rmse_exact_" if k == "bs_flat" else "fit_obj_rmse_linearised_") + k: x * 100 for k, x in r.items()}))
    pa = pd.DataFrame(recs).set_index("date"); pa.to_csv("results/phase4_daily_params.csv")
    print("\n=== daily calibrated (Q) shared parameters: quartiles (annual units) ==="); print(pa.describe().loc[["25%", "50%", "75%"]].round(4).to_string())
    p3 = pd.read_csv("results/phase3_params_primary.csv", index_col=0)["vg"]
    sP, nP, thP = p3["sigma"] / 100 * np.sqrt(252), p3["nu"] / 252, p3["theta"] / 100 * 252
    for lab, t in (("1 day", 1 / 252), ("1 month", 1 / 12)):
        sk, ku = vg_moments(sP, nP, thP, t); print(f"P (Phase 3 daily fit 2007-19, annualised sigma={sP:.3f} nu={nP:.4f} theta={thP:.3f}): horizon {lab}: skewness {sk:.2f}, excess kurtosis {ku:.2f}")
    qs_, qk_ = pa.vg_skew_1m.median(), pa.vg_exkurt_1m.median()
    print(f"Q (calibrated, per-day moments then median) horizon 1 month: skewness {qs_:.2f}, excess kurtosis {qk_:.2f}. Q-vs-P differences mix sample periods (2007-19 vs Mar-Sep 2024), and P's daily nu absorbs vol clustering; "
          "no risk-premium interpretation is attempted.")
    print("share of days with VG on a bound: nu lower:", (pa.vg_nu <= 0.0051).mean().round(3), " theta lower:", (pa.vg_theta <= -1.49).mean().round(3), " theta upper:", (pa.vg_theta >= 0.59).mean().round(3))
    # ---- figures
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, tag in zip(axs, ("ins", "oos")):
        t = bucketed(q, tag, "k", KB).drop(columns="n")
        for c in t.columns: ax.plot(range(len(t)), t[c], marker="o", label=c)
        ax.set_xticks(range(len(t))); ax.set_xticklabels([str(i) for i in t.index], rotation=20, fontsize=8); ax.set_title({"ins": "in-sample (same day)", "oos": "out-of-sample (next day)"}[tag]); ax.set_xlabel("log-moneyness bucket ln(K/F)")
    axs[0].set_ylabel("IV RMSE (vol pts)"); axs[0].legend(fontsize=6); fig.tight_layout(); fig.savefig("figures/p4_error_by_moneyness.png", dpi=130); plt.close(fig)
    for d in ("2024-07-15", "2024-06-04"):
        g = q[(q.tag == "ins") & (q.date == d)]; es = sorted(g.expiry.unique())[:4]
        fig, axs = plt.subplots(1, len(es), figsize=(4.2 * len(es), 4), sharey=False)
        for ax, e in zip(np.atleast_1d(axs), es):
            h = g[g.expiry == e].sort_values("k"); ax.scatter(h.k, h.mkt_iv, s=8, c="k", label="market")
            for mm_ in ("bs_exp", "vg", "merton", "vg_exp"): ax.plot(h.k, h["iv_" + mm_], label=LAB[mm_])
            ax.set_title(f"{d}: {e.date()} ({h.days.iloc[0]}d)", fontsize=9); ax.set_xlabel("ln(K/F)")
        np.atleast_1d(axs)[0].set_ylabel("implied vol"); np.atleast_1d(axs)[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"figures/p4_fit_{d}.png", dpi=120); plt.close(fig)
    ts = q[q.tag == "ins"].groupby("date").apply(lambda g: pd.Series({mm_: np.sqrt((((g["iv_" + mm_] - g.mkt_iv) * 100) ** 2).mean()) for mm_ in ("bs_exp", "vg", "merton", "vg_exp")}), include_groups=False)
    fig, ax = plt.subplots(figsize=(11, 4)); [ax.plot(ts.index, ts[mm_], label=LAB[mm_]) for mm_ in ts.columns]; ax.set_ylabel("daily IV RMSE (vol pts)"); ax.legend(); ax.set_title("In-sample daily pricing error"); fig.tight_layout(); fig.savefig("figures/p4_daily_rmse.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
