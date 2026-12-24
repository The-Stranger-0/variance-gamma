import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.bs import black76, implied_vol
from src.svi import svi_w, fit_svi, butterfly_g, min_total_variance
from src.clean import cross_strike_flags, estimate_forward
from src.surface import calendar_check, constant_maturity_atm, PCOLS


def test_black76_put_call_identity():
    """Identity check only: black76 builds the put from the call via parity, so this passes by construction. The DATA test is test_parity_holds_on_real_quotes."""
    F, K, T, s, df = 24000., 23500., 0.1, 0.15, np.exp(-0.07 * 0.1)
    c = black76(F, K, T, s, df, True); p = black76(F, K, T, s, df, False)
    assert abs((c - p) - df * (F - K)) < 1e-8


def test_iv_round_trip():
    for F, K, T, s in [(24000, 22000, 0.05, 0.25), (24000, 26000, 0.3, 0.12), (24000, 24000, 0.01, 0.4), (24000, 24000, 0.005, 0.1)]:
        for is_call in (True, False):
            df = np.exp(-0.07 * T)
            iv, flag = implied_vol(black76(F, K, T, s, df, is_call), F, K, T, df, is_call)
            assert flag == "ok" and abs(iv - s) < 1e-6


def test_iv_flags_arbitrage_violations():
    F, K, T, df = 24000., 23000., 0.1, 0.99
    assert implied_vol(0.5 * df * (F - K), F, K, T, df, True)[1] == "below_intrinsic"
    assert implied_vol(df * F * 1.01, F, K, T, df, True)[1] == "above_upper"
    assert implied_vol(np.nan, F, K, T, df, True)[1] == "below_intrinsic"


def test_bs_matches_known_value():
    S, r = 100., 0.05; df = np.exp(-r); F = S / df
    assert abs(black76(F, 100., 1., 0.2, df, True) - 10.4506) < 1e-3


def test_svi_fit_reproduces_curve_and_is_arbitrage_free():
    p = np.array([0.01, 0.1, -0.5, 0.0, 0.1]); T = 0.1; k = np.linspace(-0.1, 0.1, 25)
    iv = np.sqrt(svi_w(k, p) / T)
    q, rmse = fit_svi(k, iv, T)
    assert rmse < 5e-4                                   # < 0.05 vol pts
    assert np.max(np.abs(svi_w(k, q) - svi_w(k, p))) < 2e-4   # curve (not params: SVI params are weakly identified)
    assert (butterfly_g(np.linspace(-.3, .3, 200), q) > -1e-6).all() and min_total_variance(q) > 0


def test_butterfly_detects_violation_and_negative_variance():
    bad = np.array([0.001, 0.9, 0.0, 0.0, 0.01])          # sharp kink, steep wings: negative density near the vertex
    assert (butterfly_g(np.linspace(-.2, .2, 401), bad) < 0).any()
    assert min_total_variance([-0.1, 0.1, 0.0, 0.0, 0.1]) < 0


def test_cross_strike_flags():
    K = np.arange(22000, 22600, 100.)
    calls = 1000 - 1.5 * (K - 22000) + 0.001 * (K - 22000) ** 2   # decreasing, convex
    df = pd.DataFrame(dict(date="d", expiry="e", cp="CE", K=K, price=calls))
    assert not cross_strike_flags(df, 0.1).any()
    df.loc[2, "price"] += 30                                       # bump: breaks convexity (and monotonicity to the right)
    assert cross_strike_flags(df, 0.1).any()


def test_estimate_forward_recovers_F_and_drops_outlier_pair():
    F, spot, dfac = 24100., 24000., 0.995
    K = np.arange(23700, 24500, 100.)
    c = np.maximum(F - K, 0) + 150.; p = c - dfac * (F - K)      # parity holds exactly
    rows = []
    for k_, c_, p_ in zip(K, c, p):
        rows += [dict(date="d", expiry="e", K=k_, cp="CE", price=c_, df=dfac, spot=spot), dict(date="d", expiry="e", K=k_, cp="PE", price=p_, df=dfac, spot=spot)]
    o = pd.DataFrame(rows); o.loc[(o.K == 24000) & (o.cp == "CE"), "price"] += 200   # corrupt one call
    fwd, bad = estimate_forward(o, parity_tol=0.002, min_pairs=3)
    assert abs(fwd.F.iloc[0] - F) < 1e-6 and ("d", "e", 24000.) in bad


def _slice(T, w_level, kmin=-0.1, kmax=0.1):
    return dict(date=pd.Timestamp("2024-01-01"), expiry=pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(T * 365)), T=T,
                kmin=kmin, kmax=kmax, a=w_level, b=0.0, rho=0.0, m=0.0, s=0.1)


def test_calendar_check_flags_decreasing_variance():
    ok = pd.DataFrame([_slice(0.1, 0.01), _slice(0.2, 0.02)])
    bad = pd.DataFrame([_slice(0.1, 0.02), _slice(0.2, 0.01)])
    assert not calendar_check(ok).viol.any() and calendar_check(bad).viol.all()
    nov = pd.DataFrame([_slice(0.1, 0.02, -0.1, -0.05), _slice(0.2, 0.01, 0.05, 0.1)])   # no overlapping strikes => not tested
    assert len(calendar_check(nov)) == 0


def test_constant_maturity_flat_vol():
    sv = pd.DataFrame([_slice(T, 0.2**2 * T) for T in (20 / 365, 45 / 365)])
    assert abs(constant_maturity_atm(sv, 30).iloc[0] - 0.2) < 1e-9
    assert constant_maturity_atm(sv, 60).empty               # not bracketed -> NaN/absent, never extrapolated


def test_build_smoke_on_real_data():
    from src.clean import build
    o, rep, fwd = build()
    assert rep.remaining.is_monotonic_decreasing and (rep.removed >= 0).all()
    assert o.iv.between(0.01, 2).all() and not o[["F", "k", "iv", "w"]].isna().any().any()
    assert ((o.cp == "PE") == (o.K < o.F)).all()              # OTM legs only


def test_cross_strike_flags_puts_and_relative_tolerance():
    K = np.arange(22000, 22600, 100.)
    puts = 50 + 1.2 * (K - 22000) + 0.001 * (K - 22000) ** 2          # increasing, convex
    df = pd.DataFrame(dict(date="d", expiry="e", cp="PE", K=K, price=puts))
    assert not cross_strike_flags(df, 0.1).any()
    df2 = df.copy(); df2.loc[3, "price"] -= 40                          # put price falls with strike -> monotonic break
    assert cross_strike_flags(df2, 0.1).any()
    df3 = df.copy(); df3.loc[3, "price"] += 15                          # small convexity break: flagged with tight tol, ignored with relative tol
    assert cross_strike_flags(df3, 0.1, 0.0).any() and not cross_strike_flags(df3, 0.1, 0.05).any()


def test_holdout_returns_like_for_like_pair():
    from src.svi import holdout_rmse
    p = np.array([0.01, 0.1, -0.5, 0.0, 0.1]); T = 0.1; k = np.linspace(-0.1, 0.1, 25)
    iv = np.sqrt(svi_w(k, p) / T) + np.random.default_rng(0).normal(0, 0.002, len(k))
    q, _ = fit_svi(k, iv, T)
    ho, ho_full = holdout_rmse(k, iv, T, p_full=q)
    assert np.isfinite(ho) and np.isfinite(ho_full) and ho < 0.02


def test_parity_holds_on_real_quotes():
    """Put-call parity on real liquid NIFTY quotes, tested without using the estimator's own forward: within each (date, expiry), C - P = df (F - K) is a STRAIGHT LINE in K.
    Checks (1) linearity: the RMS residual of a straight-line fit of C - P on K is < 3 bp of the index level; (2) gross consistency of the slope: |slope| within 3% of 1 (this guards
    against swapped call/put columns or wrong units; it CANNOT identify the discount rate: over these maturities df = 1 and the 2-year-yield df differ by less than the scatter);
    (3) the implied annual carry ln(F/spot)/T has a plausible median (3-9%). The rate proxy itself is therefore untested (stated as a limitation)."""
    import pytest
    from src.clean import load_raw
    try: o, r = load_raw()
    except FileNotFoundError: pytest.skip("data/raw not downloaded")
    o = o.rename(columns={"TradDt": "date", "XpryDt": "expiry", "StrkPric": "K", "OptnTp": "cp", "TtlTradgVol": "vol", "OpnIntrst": "oi", "UndrlygPric": "spot"})
    o["days"] = (o.expiry - o.date).dt.days; o["T"] = o.days / 365; o["r"] = r.reindex(o.date.unique()).ffill().reindex(o.date).values
    o["df"] = np.exp(-o.r * o["T"]); o["price"] = o.ClsPric
    s = o[(o.days >= 7) & (o.vol >= 50) & (o.date.isin(sorted(o.date.unique())[::10]))]
    pv = s.pivot_table(index=["date", "expiry", "K"], columns="cp", values="price").dropna().join(s.groupby(["date", "expiry", "K"])[["df", "spot", "T"]].first()).reset_index()
    pv = pv[np.log(pv.K / pv.spot).abs() < 0.04]; resid, slope, carry = [], [], []
    for _, g in pv.groupby(["date", "expiry"]):
        if len(g) < 8: continue
        d = (g.CE - g.PE).values; b, a = np.polyfit(g.K.values, d, 1); resid.append(np.sqrt(np.mean((d - (a + b * g.K.values)) ** 2)) / g.spot.iloc[0])
        slope.append(abs(b)); carry.append(np.log(a / -b / g.spot.iloc[0]) / g["T"].iloc[0])
    assert len(resid) >= 40 and np.median(resid) < 3e-4 and abs(np.median(slope) - 1) < 0.03 and 0.03 < np.median(carry) < 0.09


def test_holm_adjustment_matches_hand_computation_and_is_monotone():
    from scripts.phase4 import holm_adjust
    p = np.array([0.01, 0.04, 0.03, 0.005])                                  # sorted: .005 .01 .03 .04 -> x4, x3, x2, x1 = .02 .03 .06 .04 -> running max .02 .03 .06 .06
    assert np.allclose(holm_adjust(p), [0.03, 0.06, 0.06, 0.02])
    assert np.all(holm_adjust(np.array([0.9, 0.8])) <= 1.0) and np.allclose(holm_adjust(np.array([0.2])), [0.2])
