import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, pytest
from scripts.phase5 import cm_series, rank_p, split_event_and_null, local_null


def test_cm_series_interpolates_between_bracketing_expiries_and_never_extrapolates():
    sv = pd.DataFrame(dict(date=pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 2), days=[10, 25, 60, 40, 90], v=[0.10, 0.20, 0.50, 1.0, 2.0]))
    out = cm_series(sv.rename(columns={"v": "x"}), "x", 30)
    assert len(out) == 1                                                            # 2 Jan: both expiries are beyond 30 days -> no value (no extrapolation)
    r = out.iloc[0]; assert abs(r.value - (0.20 + (30 - 25) / (60 - 25) * 0.30)) < 1e-12 and (r.lo_days, r.hi_days) == (25, 60)


def test_rank_p_is_exact_and_two_sided():
    null = np.arange(-50, 51) / 100.0                                              # 101 values in [-0.5, 0.5]
    assert rank_p(0.0, null) == 1.0                                               # everything is at least as large in |.| except none -> (1+101)/(1+101)
    assert abs(rank_p(0.49, null) - (1 + 4) / 102) < 1e-12                       # |null| >= 0.49: -0.5,-0.49,0.49,0.5
    assert rank_p(5.0, null) == 1 / 102                                           # larger than any null day: the smallest attainable p


def test_null_excludes_plus_minus_one_day_and_event_dates_must_exist():
    days = list(pd.bdate_range("2024-01-01", periods=30)); ev = [days[10]]
    null = split_event_and_null(days, ev)
    assert days[9] not in null and days[10] not in null and days[11] not in null and days[8] in null and len(null) == 27
    with pytest.raises(ValueError): split_event_and_null(days, [pd.Timestamp("2030-01-01")])
    ln = local_null(days, null, days[10], half=3); assert set(ln) == {days[7], days[8], days[12], days[13]}


def test_permutation_p_detects_large_moves_and_is_uniform_under_the_null():
    from scripts.phase5 import permutation_p
    rng = np.random.default_rng(0); null = rng.normal(0, 1, 400)
    assert permutation_p(np.array([6.0, -5.5]), null, rng, n_perm=2000) == 1 / 2001                 # larger than anything the null can produce: smallest attainable p
    ps = [permutation_p(rng.normal(0, 1, 3), null, rng, n_perm=300) for _ in range(300)]                 # events drawn from the SAME distribution: p roughly uniform
    assert 0.35 < np.mean(ps) < 0.65 and np.mean(np.array(ps) < 0.05) < 0.12
    loc = [rng.normal(0, 0.1, 30), rng.normal(0, 3.0, 30)]                                                # regime-matched draws: a 1.0 move is huge in the calm regime, ordinary in the wild one
    assert permutation_p(np.array([1.0, 1.0]), None, rng, n_perm=2000, per_event_nulls=loc) > permutation_p(np.array([1.0, 1.0]), None, rng, n_perm=2000, per_event_nulls=[loc[0], loc[0]])


def test_returns_use_the_previous_option_date_not_the_previous_calendar_session():
    from scripts.phase5 import returns_on_option_dates
    lv = pd.Series([100.0, 101.0, 103.0, 106.0], index=pd.to_datetime(["2024-05-16", "2024-05-17", "2024-05-18", "2024-05-21"]))     # 18 May = a special Saturday session
    opt_dates = pd.to_datetime(["2024-05-16", "2024-05-17", "2024-05-21"])                                                                  # options file has no 18 May
    r = returns_on_option_dates(lv, opt_dates)
    assert abs(r.iloc[2] - np.log(106 / 101) * 100) < 1e-12 and np.isnan(r.iloc[0])
