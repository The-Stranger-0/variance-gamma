"""Phase 3: GBM vs Student-t vs GARCH(1,1)-t vs Merton jump-diffusion vs Variance Gamma on NIFTY 50 daily log returns."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')   # 18 worker processes x many BLAS threads exhausted memory (OpenBLAS alloc failures)
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from src.clean import load_nifty_close
from src.return_models import MODELS, sample
from src.garch import fit_garch, garch_logpdf_all

START = "2007-01-01"
ORDER = ["gbm", "student", "garch_t", "merton", "vg"]
LABEL = {"gbm": "GBM (normal)", "student": "Student-t", "garch_t": "GARCH(1,1)-t", "merton": "Merton JD", "vg": "Variance Gamma"}


def load_returns():
    s = load_nifty_close()[START:]
    return (np.log(s).diff().dropna() * 100.0).rename("ret")      # percent log returns


def run_split(r, train_end):
    tr, te = r[:train_end], r[pd.Timestamp(train_end) + pd.Timedelta(days=1):]
    xtr, xte = tr.values, te.values
    rows, params, lp_te, lp_tr, extras = [], {}, {}, {}, {}
    for m in ["gbm", "student", "merton", "vg"]:
        fit, lpf, k, names = MODELS[m]
        p = fit(xtr); params[m] = dict(zip(names, p))
        lp_tr[m], lp_te[m] = lpf(xtr, p), lpf(xte, p); extras[m] = p
    gp = fit_garch(tr); params["garch_t"] = gp.to_dict()
    lp_all, z_all = garch_logpdf_all(r.values, gp)
    ntr = len(xtr); lp_tr["garch_t"], lp_te["garch_t"] = lp_all[:ntr], lp_all[ntr:]
    extras["garch_t"] = (gp, z_all)
    from arch import arch_model
    ll_fit = arch_model(xtr, mean='Constant', vol='GARCH', p=1, q=1, dist='t', rescale=False).fix(gp).loglikelihood
    assert len(xtr) >= 75, 'GARCH start-up window must lie inside train'
    assert abs(lp_tr['garch_t'].sum() - ll_fit) < 1e-6 * abs(ll_fit), (lp_tr['garch_t'].sum(), ll_fit)   # our recursion reproduces arch's train LL
    kpar = {"gbm": 2, "student": 3, "merton": 5, "vg": 4, "garch_t": 5}
    for m in ORDER:
        ll_tr, ll_te, k = lp_tr[m].sum(), lp_te[m].sum(), kpar[m]
        # paired out-of-sample comparison vs GBM: mean daily log-score difference with Newey-West (HAC, 10 lags) standard error
        dlt = lp_te[m] - lp_te["gbm"]
        if m != "gbm":
            o = sm.OLS(dlt, np.ones(len(dlt))).fit(cov_type="HAC", cov_kwds=dict(maxlags=10)); t_, se = float(o.tvalues[0]), float(o.bse[0])
        else: t_, se = np.nan, np.nan
        rows.append(dict(model=LABEL[m], k=k, n_train=len(xtr), n_test=len(xte), LL_train=ll_tr, AIC=2 * k - 2 * ll_tr, BIC=k * np.log(len(xtr)) - 2 * ll_tr,
                         LL_test=ll_te, LL_test_per_obs=ll_te / len(xte), test_minus_gbm_per_obs=dlt.mean(), HAC_t_vs_gbm=t_))
    return pd.DataFrame(rows), params, lp_tr, lp_te, extras, tr, te


def kupiec_p(x, n, a):
    """Kupiec proportion-of-failures test: H0 = true exceedance probability is a. Returns p-value (ignores clustering)."""
    if x == 0 or x == n: ll1 = 0.0                        # boundary: x*log(x/n) or (n-x)*log(1-x/n) -> 0
    else: ll1 = x * np.log(x / n) + (n - x) * np.log(1 - x / n)
    lr = -2 * ((n - x) * np.log(1 - a) + x * np.log(a) - ll1)
    return float(stats.chi2.sf(lr, 1))


def coverage_table(extras, data, z_slice, params, lower_only=False):
    """Share of `data` below the model's own a-quantile (expected = a), with Kupiec p-values. For GARCH-t the standardised residuals are used.
    Returns (coverage table, p-value table). Tails are what option pricing needs."""
    rng = np.random.default_rng(1); out = []
    x = data.values
    for m in ORDER:
        for a in (0.001, 0.01, 0.05, 0.95, 0.99, 0.999):
            if m == "garch_t":
                gp = extras[m][0]; nu = gp["nu"]; scale = np.sqrt((nu - 2) / nu)
                z = extras[m][1][z_slice]; q = stats.t.ppf(a, nu) * scale; hits = int((z < q).sum())
            else:
                q = np.quantile(sample(m, list(params[m].values()), 1_000_000, rng), a); hits = int((x < q).sum())
            out.append((LABEL[m], a, hits / len(x), kupiec_p(hits, len(x), a)))
    d = pd.DataFrame(out, columns=["model", "a", "cov", "p"])
    order = [LABEL[m] for m in ORDER]
    return d.pivot(index="model", columns="a", values="cov").loc[order], d.pivot(index="model", columns="a", values="p").loc[order]


def robustness_pairs(lp_te, te):
    """Paired log-score differences (HAC t) for the key comparisons, full test window vs excluding 2020 vs excluding the 10 most influential days."""
    res = []
    yrs = te.index.year.values
    for a, b in [("vg", "student"), ("vg", "merton"), ("garch_t", "vg")]:
        d = lp_te[a] - lp_te[b]
        sets = {"all test days": np.ones(len(d), bool), "excluding 2020": yrs != 2020}
        infl = np.argsort(-np.abs(d - d.mean()))[:10]; mask = np.ones(len(d), bool); mask[infl] = False; sets["excluding 10 most influential days"] = mask
        for nm, mk in sets.items():
            o = sm.OLS(d[mk], np.ones(mk.sum())).fit(cov_type="HAC", cov_kwds=dict(maxlags=10))
            res.append(dict(pair=f"{LABEL[a]} minus {LABEL[b]}", sample=nm, mean_per_day=d[mk].mean(), HAC_t=float(o.tvalues[0])))
    return pd.DataFrame(res)


def qq_plot(params, extras, tr, te, path):
    rng = np.random.default_rng(2)
    fig, axs = plt.subplots(2, 5, figsize=(19, 7.5))
    for row, (data, name, z_off) in enumerate([(tr, "train", 0), (te, "test", len(tr))]):
        n = len(data); pp = (np.arange(1, n + 1) - 0.5) / n; emp = np.sort(data.values)
        for j, m in enumerate(ORDER):
            ax = axs[row, j]
            if m == "garch_t":
                gp, z = extras[m]; nu = gp["nu"]; sc = np.sqrt((nu - 2) / nu)
                x = stats.t.ppf(pp, nu) * sc; y = np.sort(z[z_off:z_off + n]); ax.set_xlabel("model quantile (std. residual)")
            else:
                x = np.quantile(sample(m, list(params[m].values()), 600_000, rng), pp); y = emp; ax.set_xlabel("model quantile (% return)")
            ax.scatter(x, y, s=4); lim = [min(x.min(), y.min()), max(x.max(), y.max())]; ax.plot(lim, lim, "r-", lw=1)
            ax.set_title(f"{LABEL[m]} ({name})"); ax.set_ylabel("empirical quantile")
    fig.suptitle("QQ plots: points on the red line = model quantiles match data. Tails bending away = misfit"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    r = load_returns()
    print(f"{len(r)} daily returns {r.index[0].date()}..{r.index[-1].date()}; skew {stats.skew(r):.2f}, excess kurtosis {stats.kurtosis(r):.1f}")
    for tag, train_end in [("primary", "2019-12-31"), ("alt", "2016-12-31")]:
        tab, params, lp_tr, lp_te, extras, tr, te = run_split(r, train_end)
        print(f"\n=========== {tag} split: train {tr.index[0].date()}..{tr.index[-1].date()} (n={len(tr)}), test {te.index[0].date()}..{te.index[-1].date()} (n={len(te)}) ===========")
        pd.set_option("display.width", 250); print(tab.round(3).to_string(index=False))
        tab.to_csv(f"results/phase3_table_{tag}.csv", index=False)
        pd.DataFrame(params).to_csv(f"results/phase3_params_{tag}.csv")
        print("\nparameters (percent-return units, per day):"); print(pd.DataFrame(params).round(4).to_string())
        # VG vs best iid rival, paired test
        for rival in ("student", "merton"):
            dl = lp_te["vg"] - lp_te[rival]; o = sm.OLS(dl, np.ones(len(dl))).fit(cov_type="HAC", cov_kwds=dict(maxlags=10))
            print(f"VG minus {rival}: mean {dl.mean():+.4f} per day (HAC t={o.tvalues[0]:.2f})")
        dl = lp_te["garch_t"] - lp_te["vg"]; o = sm.OLS(dl, np.ones(len(dl))).fit(cov_type="HAC", cov_kwds=dict(maxlags=10))
        print(f"GARCH-t minus VG: mean {dl.mean():+.4f} per day (HAC t={o.tvalues[0]:.2f})")
        ntr = len(tr)
        cov, pv = coverage_table(extras, te, slice(ntr, None), params); print("\nTEST-set tail coverage (expected = column header):"); print(cov.round(4).to_string())
        print("Kupiec p-values (ignore clustering; small p = coverage differs from nominal):"); print(pv.round(3).to_string()); cov.to_csv(f"results/phase3_coverage_{tag}.csv")
        cov_tr, pv_tr = coverage_table(extras, tr, slice(0, ntr), params); print("\nTRAIN-set (in-sample) tail coverage:"); print(cov_tr.round(4).to_string())
        rb = robustness_pairs(lp_te, te); print("\nrobustness of paired comparisons:"); print(rb.round(3).to_string(index=False)); rb.to_csv(f"results/phase3_robustness_{tag}.csv", index=False)
        if tag == "primary": qq_plot(params, extras, tr, te, "figures/p3_qq.png")
    # expanding-window annual refit: separates shape from the 'frozen volatility level' effect
    from concurrent.futures import ProcessPoolExecutor
    from src.rolling import score_year
    years = list(range(2020, 2027))
    with ProcessPoolExecutor(7) as ex:
        res = list(ex.map(score_year, [(r.values, r.index, y) for y in years]))
    dates = res[0][1]
    for _, dt, _ in res[1:]: dates = dates.append(dt)
    lp = {m: np.concatenate([o[m] for _, _, o in res]) for m in ORDER}
    n = len(dates); print(f"\n=========== rolling (expanding window, refit each 1 Jan) test years {years[0]}..{years[-1]}, n={n} ===========")
    rows = []
    for m in ORDER:
        d = lp[m] - lp["gbm"]
        o = sm.OLS(d, np.ones(n)).fit(cov_type="HAC", cov_kwds=dict(maxlags=10)) if m != "gbm" else None
        rows.append(dict(model=LABEL[m], LL_test=lp[m].sum(), per_obs=lp[m].mean(), minus_gbm_per_obs=d.mean(), HAC_t_vs_gbm=float(o.tvalues[0]) if o is not None else np.nan))
    rt = pd.DataFrame(rows); print(rt.round(3).to_string(index=False)); rt.to_csv("results/phase3_rolling_table.csv", index=False)
    for a, b in [("vg", "student"), ("vg", "merton"), ("garch_t", "vg")]:
        d = lp[a] - lp[b]; o = sm.OLS(d, np.ones(n)).fit(cov_type="HAC", cov_kwds=dict(maxlags=10))
        print(f"rolling {LABEL[a]} minus {LABEL[b]}: mean {d.mean():+.4f} per day (HAC t={o.tvalues[0]:.2f})")
    # stats of train vs test
    for nm, x in [("train 2007-2019", r[:"2019-12-31"]), ("test 2020-26", r["2020-01-01":])]:
        print(f"{nm}: std {x.std():.3f} skew {stats.skew(x):.2f} exkurt {stats.kurtosis(x):.1f} min {x.min():.1f} max {x.max():.1f}")


if __name__ == "__main__":
    main()
