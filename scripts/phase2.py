"""Phase 2 driver: clean quotes -> SVI per expiry -> honest arbitrage checks -> constant-maturity ATM series -> sensitivity."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')   # 18 worker processes x many BLAS threads exhausted memory (OpenBLAS alloc failures)
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.clean import build, load_raw
from src.surface import fit_surface, keep, calendar_check, constant_maturity_atm, PCOLS
from src.svi import svi_w

EVENTS = [("2024-06-04", "election result"), ("2024-07-23", "Budget")]


def summarise(o, sv, cal):
    s = sv[sv.days.between(14, 45)]
    cm = constant_maturity_atm(sv, 30)
    return {"clean IVs": len(o), "SVI slices": len(sv), "median 30d const-maturity ATM IV": cm.median(),
            "median SVI skew 14-45d (vol pts)": s.svi_skew.median() * 100, "median market skew 14-45d (vol pts)": s.mkt_skew.median() * 100,
            "median in-sample RMSE (vol pts)": sv.rmse_iv.median() * 100, "median hold-out RMSE (vol pts)": sv.holdout_rmse_iv.median() * 100,
            "butterfly viol, data range": sv.bfly_data.mean(), "butterfly viol, |k|<=0.30": sv.bfly_30.mean(),
            "calendar viol (pairs, data range)": cal.viol.mean() if len(cal) else np.nan}


def main():
    o, rep, fwd = build()
    sv_all, elig = fit_surface(o); sv = keep(sv_all)
    cal = calendar_check(sv)
    rep.to_csv("results/phase2_filter_report.csv", index=False); elig.to_csv("results/phase2_svi_eligibility.csv", index=False)
    sv_all.to_csv("results/phase2_svi_params_all_incl_gated.csv", index=False); sv.to_csv("results/phase2_svi_params.csv", index=False); cal.to_csv("results/phase2_calendar_pairs.csv", index=False)
    print(rep.to_string()); print(elig.to_string())

    # forward sanity with the actual r series (implied carry q = r - ln(F/S)/T)
    _, r = load_raw()
    spot = o.groupby(["date", "expiry"]).spot.first(); f = fwd.join(spot)
    f["T"] = (f.index.get_level_values("expiry") - f.index.get_level_values("date")).days / 365
    f["r"] = r.reindex(f.index.get_level_values("date").unique()).ffill().reindex(f.index.get_level_values("date")).values
    f = f[f["T"] >= 14 / 365]; f["q"] = f.r - np.log(f.F / f.spot) / f["T"]
    print("\nimplied dividend yield q (T>=14d): median %.4f, IQR [%.4f, %.4f], min %.3f max %.3f (noisy: option closes not synchronous with index)" %
          (f.q.median(), f.q.quantile(.25), f.q.quantile(.75), f.q.min(), f.q.max()))

    print("\n=== SVI parameter health ===")
    print(f"m on bound (|m|>=0.19): {(sv.m.abs() >= 0.19).mean():.1%} | rho on bound (|rho|>=0.94): {(sv.rho.abs() >= 0.94).mean():.1%} | "
          f"rho>0: {(sv.rho > 0).mean():.1%} | min total variance <=0: {(sv.min_w <= 0).mean():.1%}")
    hit = pd.DataFrame({"m": sv.m.abs() >= 0.19, "rho": sv.rho.abs() >= 0.94, "s_hi": sv.s >= 0.49, "s_lo": sv.s <= 0.0105, "b_hi": sv.b >= 0.99})
    print("share of kept slices with a parameter on a bound:", hit.mean().round(3).to_dict(), "| any:", round(hit.any(axis=1).mean(), 3),
          "-> SVI parameters are weakly identified; treat the CURVE as the result, not the parameters")
    gt = sv_all[sv_all.gated][["date", "expiry", "n", "rmse_iv", "rho", "svi_skew", "mkt_skew"]]
    print("\ngated (dropped) slices:"); print(gt.to_string(float_format=lambda v: f'{v:.4f}'))
    print("\n=== Fit quality (vol pts) ===")
    print(sv.groupby(pd.cut(sv.n, [0, 15, 30, 60, 500]), observed=True)[["rmse_iv", "holdout_rmse_iv", "holdout_fullfit_rmse_iv"]].median().mul(100).round(3).to_string())
    print("hold-out refit error vs FULL-fit error on the same held-out points (vol pts): median %.3f vs %.3f; median per-slice ratio %.2f" %
          (sv.holdout_rmse_iv.median() * 100, sv.holdout_fullfit_rmse_iv.median() * 100, (sv.holdout_rmse_iv / sv.holdout_fullfit_rmse_iv).median()))
    print("overall median in-sample (all points) %.3f; 95th pct hold-out %.3f" % (sv.rmse_iv.median() * 100, sv.holdout_rmse_iv.quantile(.95) * 100))
    print("\n=== Butterfly arbitrage (share of slices with negative density), by k-range tested ===")
    print(f"within each slice's own data range: {sv.bfly_data.mean():.1%} | |k|<=0.15: {sv.bfly_15.mean():.1%} | |k|<=0.30: {sv.bfly_30.mean():.1%}")
    print("\n=== Calendar arbitrage (adjacent expiries, only where BOTH have quotes) ===")
    print(f"pairs tested: {len(cal)}; violating (fall >0.5% of w): {cal.viol.mean():.1%}; any fall (strict): {cal.viol_strict.mean():.1%}; "
          f"days with >=1 violating pair: {cal[cal.viol].date.nunique()}/{cal.date.nunique()}; worst fall: {cal.worst_rel.min():.1%} of w")
    for rt in (0.001, 0.02, 0.05):
        c2 = calendar_check(sv, rel_tol=rt); print(f"   calendar tolerance {rt:.1%}: violating pairs {c2.viol.mean():.1%}")
    print("\n=== Skew by tenor: IV(k=-4%) - IV(k=+4%), vol pts (market from quotes / SVI) ===")
    sk = sv.dropna(subset=["mkt_skew"]).groupby(pd.cut(sv.days, [6, 14, 30, 60, 400]), observed=True)[["mkt_skew", "svi_skew"]].median().mul(100).round(2)
    print(sk.to_string())

    cm30, cm60 = constant_maturity_atm(sv, 30), constant_maturity_atm(sv, 60)
    print("\n=== Constant-maturity 30d ATM IV around the election ===")
    print(cm30["2024-05-28":"2024-06-07"].round(4).to_string())
    print("\n30d CM ATM IV, 5-9 Aug (global sell-off of 5 Aug; unrelated to the Budget) region:"); print(cm30["2024-07-30":"2024-08-09"].round(4).to_string())
    pd.concat([cm30, cm60], axis=1).to_csv("results/phase2_cm_atm.csv")

    # ---- figures
    def smile(day, ax):
        g = o[o.date == day]
        for e, h in g.groupby("expiry"):
            if h.days.iloc[0] > 100 or len(h) < 5: continue
            s = sv[(sv.date == day) & (sv.expiry == e)]
            l = ax.scatter(h.k, h.iv, s=6, alpha=.6)
            c = l.get_facecolor()[0]
            if len(s):
                p = s.iloc[0][PCOLS].values.astype(float); kk = np.linspace(h.k.min(), h.k.max(), 100)
                ax.plot(kk, np.sqrt(svi_w(kk, p) / h["T"].iloc[0]), color=c, label=f"{e.date()} ({h.days.iloc[0]}d)")
            else:
                ax.plot([], [], color=c, ls=":", label=f"{e.date()} ({h.days.iloc[0]}d, not fit)")
        ax.set_title(str(pd.Timestamp(day).date())); ax.set_xlabel("log-moneyness ln(K/F)"); ax.legend(fontsize=7)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, d in zip(axs, ["2024-05-31", "2024-06-04", "2024-06-05"]): smile(pd.Timestamp(d), ax)
    axs[0].set_ylabel("implied vol"); fig.suptitle("NIFTY smiles: dots = market OTM quotes, lines = regularised SVI fit")
    fig.tight_layout(); fig.savefig("figures/p2_smiles.png", dpi=130); plt.close(fig)

    fig = plt.figure(figsize=(13, 5.5))
    for i, d in enumerate(["2024-05-31", "2024-06-04"]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d"); s = sv[(sv.date == d) & (sv.days < 100)]
        kk = np.linspace(-0.08, 0.08, 40)
        Z = np.array([np.sqrt(svi_w(kk, r_[PCOLS].values.astype(float)) / r_["T"]) for _, r_ in s.iterrows()])
        X, Y = np.meshgrid(kk, s.days.values); ax.plot_surface(X, Y, Z, cmap="viridis", alpha=.9)
        ax.set_xlabel("ln(K/F)"); ax.set_ylabel("days to expiry"); ax.set_zlabel("IV"); ax.set_title(d)
    fig.tight_layout(); fig.savefig("figures/p2_surface3d.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    alld = pd.date_range(sv.date.min(), sv.date.max(), freq="B")
    cm30.reindex(alld).plot(ax=ax, label="30-day constant maturity"); cm60.reindex(alld).plot(ax=ax, label="60-day constant maturity (gaps = no bracketing expiry)")
    for d, t in EVENTS:
        ax.axvline(pd.Timestamp(d), color="grey", ls="--"); ax.text(pd.Timestamp(d), ax.get_ylim()[1] * .97, t, fontsize=8, ha="right")
    ax.set_ylabel("ATM implied vol"); ax.legend(); ax.set_title("NIFTY constant-maturity ATM IV (SVI, interpolated in total variance), Mar-Sep 2024")
    fig.tight_layout(); fig.savefig("figures/p2_atm_term.png", dpi=130); plt.close(fig)

    # ---- sensitivity: every variant changes something it can affect; all days, same summary statistics
    base = summarise(o, sv, cal); rows = {"base": base}
    variants = {"min_volume=10": dict(min_volume=10), "min_volume=200": dict(min_volume=200),
                "min_pairs=6 (forward)": dict(min_pairs=6), "parity_tol=0.5%": dict(parity_tol=0.005), "parity_tol=0.1%": dict(parity_tol=0.001),
                "cross-strike tol loose": dict(cross_tol=1.0, cross_rel=0.05), "cross-strike tol tight": dict(cross_tol=0.25, cross_rel=0.01),
                "max_abs_k=0.08": dict(max_abs_k=0.08)}
    fitvars = {"SVI no penalties": dict(lam_bfly=0.0, lam_pos=0.0, lam_ridge=0.0), "SVI butterfly penalty x10": dict(lam_bfly=0.5),
               "SVI butterfly penalty x100": dict(lam_bfly=5.0), "SVI ridge on m = 0": dict(lam_ridge=0.0), "SVI s<=1, b<=2, |m|<=0.4": dict(s_hi=1.0, b_hi=2.0, m_hi=0.4)}
    for name, cfg in fitvars.items():
        sv2, _ = fit_surface(o, cfg=cfg); sv2 = keep(sv2); rows[name] = summarise(o, sv2, calendar_check(sv2)); print("done", name, flush=True)
    for name, kw in variants.items():
        o2, _, _ = build(kw); sv2, _ = fit_surface(o2); sv2 = keep(sv2); rows[name] = summarise(o2, sv2, calendar_check(sv2))
        print("done", name, flush=True)
    tab = pd.DataFrame(rows).T; tab.to_csv("results/phase2_sensitivity.csv")
    pd.set_option("display.width", 250); print("\n=== Sensitivity (all days) ==="); print(tab.round(4).to_string())


if __name__ == "__main__":
    main()
