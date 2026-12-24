import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.pricing import cos_price
from src.bs import implied_vol
from src.calibrate import calibrate_day, fit, group_quotes


def synthetic_chain(model, p, days=(14, 30, 60), F=22500.0, r=0.065):
    rows = []
    for d in days:
        T = d / 365; df = np.exp(-r * T); K = F * np.exp(np.linspace(-0.09, 0.09, 31))
        call = K >= F; pr = cos_price(model, p, F, K, T, df, is_call=call)
        for k_, p_, c_ in zip(K, pr, call):
            iv = implied_vol(p_, F, k_, T, df, c_)[0]
            rows.append(dict(date=pd.Timestamp("2024-01-01"), expiry=pd.Timestamp("2024-01-01") + pd.Timedelta(days=d), K=k_, price=p_, F=F, T=T, df=df, cp="CE" if c_ else "PE", iv=iv))
    return pd.DataFrame(rows)


def test_vg_calibration_recovers_parameters_from_vg_prices():
    p = (0.15, 0.15, -0.30); g = synthetic_chain("vg", p)
    q = list(group_quotes(g).values())
    est, rmse = fit("vg", q)
    assert rmse < 1e-3                                      # < 0.1 vol point
    assert np.allclose(est, p, rtol=0.1, atol=0.03), (est, p)


def test_bs_cannot_fit_a_skewed_surface_but_vg_can():
    g = synthetic_chain("vg", (0.15, 0.15, -0.30))
    _, params, rmse, flags = calibrate_day((pd.Timestamp("2024-01-01"), g))
    assert rmse["vg"] < 0.1 * rmse["bs_flat"]               # VG-generated data: VG fits far better than a flat vol


def test_bs_fit_is_the_exact_iv_rmse_minimiser_for_a_skewed_surface():
    g = synthetic_chain("vg", (0.15, 0.15, -0.30), days=(30,))
    q = list(group_quotes(g).values()); est, rmse = fit("bs", q); iv = q[0]["iv"]
    assert abs(est[0] - iv.mean()) < 1e-12                                          # closed form: the mean market IV
    for s in (est[0] - 0.002, est[0] + 0.002): assert np.sqrt(np.mean((iv - s) ** 2)) > rmse          # any other vol is worse on the reported metric
    flat = synthetic_chain("bs", (0.18,)); e2, r2 = fit("bs", list(group_quotes(flat).values()))
    assert abs(e2[0] - 0.18) < 1e-6 and r2 < 1e-6


def test_merton_calibration_recovers_merton_parameters():
    p = (0.10, 2.0, -0.06, 0.08); g = synthetic_chain("merton", p)
    q = list(group_quotes(g).values()); est, rmse = fit("merton", q)
    assert rmse < 1e-3                                       # < 0.1 vol point on its own prices (pricing-error floor of the optimiser)
    # Merton parameters are weakly identified (lambda vs sigJ trade off), so check the fitted SURFACE matches rather than each parameter
    from src.calibrate import model_prices
    for e_, qq in group_quotes(g).items():
        assert np.max(np.abs(model_prices("merton", est, qq) - qq["P"]) / qq["vega"]) < 3e-3


def test_evaluate_day_oos_uses_day_t_parameters_and_prior_day_svi_in_vol_terms():
    from src.calibrate import evaluate_day
    from src.svi import svi_w
    g1 = synthetic_chain("vg", (0.15, 0.15, -0.30), days=(14, 30)); g1["date"] = pd.Timestamp("2024-01-01")
    # day 2 = next trading day after a weekend gap: same expiries, 3 days closer, re-priced from the same VG surface
    rows2 = []
    for e, h in g1.groupby("expiry"):
        T2 = h["T"].iloc[0] - 3 / 365; df2 = np.exp(-0.065 * T2); K = h.K.values; call = (h.cp == "CE").values
        pr = cos_price("vg", (0.15, 0.15, -0.30), 22500.0, K, T2, df2, is_call=call)
        for k_, p_, c_ in zip(K, pr, call):
            rows2.append(dict(date=pd.Timestamp("2024-01-04"), expiry=e, K=k_, price=p_, F=22500.0, T=T2, df=df2, cp="CE" if c_ else "PE", iv=implied_vol(p_, 22500.0, k_, T2, df2, c_)[0]))
    g2 = pd.DataFrame(rows2)
    _, params, _, _ = calibrate_day((pd.Timestamp("2024-01-01"), g1))
    sp = np.array([0.005, 0.1, -0.5, 0.0, 0.1])
    svi = {e: (sp, float(h["T"].iloc[0])) for e, h in g1.groupby("expiry")}
    out = evaluate_day((pd.Timestamp("2024-01-01"), g1, params, g2, svi))
    oos = [r for r in out if r["tag"] == "oos"]
    assert len(oos) == 2 and all((r["gap"] == 3).all() and (r["pdate"] == np.datetime64("2024-01-01")).all() for r in oos)
    r = oos[0]; e = sorted(svi)[0]; k = r["k"]
    # prior-day SVI IV = sqrt(w_t(k) / T_t) with the CALIBRATION-day maturity, not the test-day maturity
    assert np.allclose(r["iv_svi"], np.sqrt(svi_w(k, sp) / svi[e][1]))
    assert not np.allclose(r["iv_svi"], np.sqrt(svi_w(k, sp) / (svi[e][1] - 3 / 365)))          # differs from the (wrong) test-day-maturity conversion
    # VG shared parameters from day t price day t+1 of a VG-generated surface almost perfectly (the same surface, shorter maturity)
    assert np.nanmax(np.abs(r["iv_vg"] - r["mkt_iv"])) < 0.01


def test_skew_table_and_paired_on_synthetic_quotes():
    from scripts.phase4 import skew_table, paired, ALL
    rng = np.random.default_rng(0); rows = []
    skew_of = {"vg": 0.040, "merton": 0.016}                                             # model skews (IV(-4%) - IV(+4%)) built in on purpose; market = 0.032
    for d in pd.date_range("2024-01-01", periods=12):
        k = np.linspace(-0.1, 0.1, 21); mkt = 0.15 - 0.4 * k                              # market skew 0.4 * 0.08 = 0.032
        df = pd.DataFrame(dict(tag="oos", date=d, expiry=pd.Timestamp("2024-03-01"), k=k, days=30, mkt_iv=mkt))
        for m in ALL: df["iv_" + m] = 0.15 - skew_of.get(m, 0.0) / 0.08 * k + (0.002 if m == "vg" else 0.02) * (1 + rng.normal(0, 0.1))  # slope -skew/0.08 -> skew as set
        df["iv_bs_flat"] = df["iv_bs_exp"] = 0.15                                           # flat smiles: no skew
        rows.append(df)
    q = pd.concat(rows); sk = skew_table(q)
    a = sk[(sk.tag == "oos") & (sk.tenor == "all")].set_index("model")
    assert abs(a.loc["VG shared (3)", "mkt_skew"] - 3.2) < 1e-6
    assert abs(a.loc["VG shared (3)", "model_skew"] - 4.0) < 1e-6 and abs(a.loc["Merton shared (4)", "model_skew"] - 1.6) < 1e-6      # the table reproduces the skews built in
    assert abs(a.loc["BS per expiry (E)", "model_skew"]) < 1e-9
    assert a.loc["VG shared (3)", "model_skew"] > a.loc["Merton shared (4)", "model_skew"] > 0           # the skew table orders models by their skew
    assert a.loc["VG shared (3)", "bias"] > 0 > a.loc["BS flat (1 param)", "bias"]                        # VG overstates, flat BS understates
    pr = paired(q, "oos", "vg", "merton")
    assert pr["mean_MSE_diff"] < 0 and pr["share_days_a_better"] == 1.0


def test_exact_iv_objective_is_zero_at_the_true_parameters_and_positive_elsewhere():
    from scripts.phase4_exact_iv_check import iv_resid
    p = (0.15, 0.15, -0.30); qs = list(group_quotes(synthetic_chain("vg", p)).values())
    assert np.sqrt(np.mean(iv_resid("vg", np.array(p), qs) ** 2)) < 2e-4                                  # < 0.02 vol pt (pricer + IV inversion noise)
    assert np.sqrt(np.mean(iv_resid("vg", np.array([0.15, 0.15, -0.10]), qs) ** 2)) > 5e-3                 # a wrong theta is clearly worse


def test_global_check_wide_bounds_contain_the_production_bounds():
    """Configuration sanity only (a constants comparison): the 'wider box' of the global check really is wider than the production bounds."""
    from scripts.phase4_global_check import WIDE
    from src.calibrate import BOUNDS
    for m in ("vg", "merton"):
        assert np.all(np.array(WIDE[m][0]) <= np.array(BOUNDS[m][0])) and np.all(np.array(WIDE[m][1]) >= np.array(BOUNDS[m][1]))


def _toy_quotes():
    rng = np.random.default_rng(3); rows = []
    for i, d in enumerate(pd.date_range("2024-01-01", periods=30)):
        k = np.linspace(-0.1, 0.1, 11); mkt = 0.15 + 0.0 * k
        df = pd.DataFrame(dict(tag="oos", date=d, expiry=pd.Timestamp("2024-03-01"), k=k, days=30, mkt_iv=mkt, mkt_price=100.0))
        for m in __import__("scripts.phase4", fromlist=["ALL"]).ALL:
            err = {"vg": 0.01, "merton": 0.02}.get(m, 0.03) * (1 + 0.3 * np.sin(i / 3)) * np.where(k < 0, 1, -1)       # known per-model error pattern, day-varying scale
            df["iv_" + m] = mkt + err; df["p_" + m] = 100.0 + 2 * err * 1000
        rows.append(df)
    return pd.concat(rows)


def test_metrics_rmse_bias_and_buckets_equal_hand_computation():
    from scripts.phase4 import metrics, bucketed, LAB
    q = _toy_quotes(); m = metrics(q).query("tag == 'oos'").set_index("model"); e = (q.iv_vg - q.mkt_iv) * 100
    assert abs(m.loc[LAB["vg"], "IV_RMSE"] - np.sqrt((e**2).mean())) < 1e-9 and abs(m.loc[LAB["vg"], "IV_bias"] - e.mean()) < 1e-9
    b = bucketed(q, "oos", "k", [-0.12, 0.0, 0.12])
    left = q[q.k <= 0]                                                      # pd.cut buckets are (a, b]: k = 0 belongs to the left bucket
    assert abs(b[LAB["merton"]].iloc[0] - np.sqrt((((left.iv_merton - left.mkt_iv) * 100) ** 2).mean())) < 1e-9
    assert b.n.iloc[0] == len(left) and b.n.sum() == len(q)


def test_paired_hac_t_matches_a_hand_written_newey_west_calculation():
    """Independent of statsmodels: Newey-West (Bartlett weights, 5 lags) variance of the mean of the per-day MSE differences, written out with numpy."""
    from scripts.phase4 import paired
    q = _toy_quotes(); r = paired(q, "oos", "vg", "merton")
    x = q.groupby("date").apply(lambda g: (((g.iv_vg - g.mkt_iv) * 100) ** 2).mean() - (((g.iv_merton - g.mkt_iv) * 100) ** 2).mean(), include_groups=False).values
    n = len(x); u = x - x.mean(); L = 5; gam = lambda l: (u[l:] * u[:n - l]).sum() / n
    S = gam(0) + 2 * sum((1 - l / (L + 1)) * gam(l) for l in range(1, L + 1))              # long-run variance of the daily differences
    assert abs(r["HAC_t"] - x.mean() / np.sqrt(S / n)) < 1e-9 and abs(r["mean_MSE_diff"] - x.mean()) < 1e-12 and r["days"] == 30 and r["share_days_a_better"] == 1.0
