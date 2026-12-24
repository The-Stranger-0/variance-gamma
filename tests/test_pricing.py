import sys; sys.path.insert(0, ".")
import numpy as np
from scipy.integrate import quad
from src.bs import black76
from src.pricing import cos_price
from src.return_models import vg_logpdf

F, df = 22500.0, np.exp(-0.07 * 0.1)


def test_cos_bs_matches_black76():
    K = np.array([20000, 21500, 22500, 23500, 25000.]); T, s = 0.1, 0.18
    ref = np.array([black76(F, k, T, s, df, k >= F) for k in K])
    assert np.allclose(cos_price("bs", (s,), F, K, T, df), ref, rtol=1e-6, atol=1e-6)


def test_vg_matches_direct_integration_of_density():
    # nu/T < 2 so the unit-time density is bounded at 0 (for nu/T >= 2 it has a spike that numerical quadrature handles badly)
    s, nu, th, T = 0.18, 0.1, -0.15, 0.1
    # X_T ~ unit-time VG(sigma*sqrt(T), theta*T, nu/T) in src.return_models' parameterisation; add martingale drift w*T
    w = np.log(1 - th * nu - 0.5 * s**2 * nu) / nu
    for K in (20500., 22500., 24000.):
        pdf = lambda z: np.exp(vg_logpdf(np.array([z]), (0.0, s * np.sqrt(T), th * T, nu / T))[0])
        pay = lambda z: max(F * np.exp(z + w * T) - K, 0.0) if K >= F else max(K - F * np.exp(z + w * T), 0.0)
        ref = df * quad(lambda z: pay(z) * pdf(z), -1.5, 1.5, limit=400, points=[-0.2, 0, 0.2], epsabs=1e-7)[0]
        assert abs(cos_price("vg", (s, nu, th), F, [K], T, df)[0] - ref) < 2e-3 * max(ref, 1.0) + 1e-3


def test_vg_martingale_and_put_call_parity():
    s, nu, th, T = 0.2, 0.3, -0.2, 0.08
    K = np.array([22000., 23000.])
    c = cos_price("vg", (s, nu, th), F, K, T, df, is_call=np.array([True, True]))
    p = cos_price("vg", (s, nu, th), F, K, T, df, is_call=np.array([False, False]))
    assert np.allclose(c - p, df * (F - K), atol=1e-3)           # the forward is a martingale (gamma-mixture quadrature error << 1e-3 INR)


def test_vg_converges_to_bs_when_nu_small():
    K = np.array([21500., 22500., 23500.]); T, s = 0.1, 0.18
    assert np.allclose(cos_price("vg", (s, 1e-6, 0.0), F, K, T, df), cos_price("bs", (s,), F, K, T, df), rtol=2e-3, atol=1e-2)


def test_merton_series_vs_independent_cos_over_a_grid_of_mild_parameters():
    """Two independent algorithms (Poisson-mixture series vs cosine expansion) must agree where COS is reliable (jump sd <= 0.2, T >= 14d)."""
    rng = np.random.default_rng(1); K = F * np.exp(np.linspace(-0.12, 0.08, 30))
    for _ in range(12):
        p = (rng.uniform(0.05, 0.3), rng.uniform(0.2, 6), rng.uniform(-0.15, 0.05), rng.uniform(0.02, 0.2)); T = rng.uniform(14, 120) / 365
        a, b = cos_price("merton", p, F, K, T, df), cos_price("merton_cos", p, F, K, T, df, N=2048)
        assert np.max(np.abs(a - b)) < 0.02, (p, T)                      # INR


def test_merton_series_matches_independent_fourier_integral_including_extreme_corners():
    """Lewis (2001) Fourier-integral price (different algorithm, no truncation) vs the Poisson-mixture series, OTM legs, to 1e-3 INR (prices are 1-1000 INR)."""
    from tests.reference import lewis_otm
    K = F * np.exp(np.array([-0.1, -0.05, -0.02, 0.03, 0.06]))
    for p, d in [((0.02, 0.5, -0.6, 0.8), 7), ((0.10, 100.0, -0.005, 0.01), 7), ((0.1, 2.0, -0.06, 0.08), 30), ((0.15, 30.0, -0.02, 0.8), 90), ((0.05, 5.0, -1.4, 1.4), 14)]:
        T = d / 365; dfm = np.exp(-0.07 * T); ser = cos_price("merton", p, F, K, T, dfm)
        ref = np.array([lewis_otm("merton", p, F, k, T, dfm) for k in K])
        assert np.max(np.abs(ser - ref)) < 1e-3, (p, d, ser - ref)


def test_merton_lam_to_zero_is_bs_and_series_honours_martingale():
    K = np.array([21000., 22500., 24000.]); T = 0.05
    assert np.allclose(cos_price("merton", (0.2, 1e-12, -0.1, 0.1), F, K, T, df), cos_price("bs", (0.2,), F, K, T, df), rtol=1e-6, atol=1e-6)
    p = (0.15, 3.0, -0.08, 0.12)                                           # E[F_T] = F  <=>  C - P = df (F - K) for every strike
    c = cos_price("merton", p, F, K, T, df, is_call=np.ones(3, bool)); pu = cos_price("merton", p, F, K, T, df, is_call=np.zeros(3, bool))
    assert np.allclose(c - pu, df * (F - K), atol=1e-6 * F)


def test_vg_mixture_matches_independent_fourier_integral_across_the_calibration_box():
    """The VG production pricer (gamma mixture of Black prices) vs Lewis' Fourier integral at fitted-like AND extreme parameters (nu up to 1, 7 days, theta -1.5..0.6):
    implied-vol error < 0.02 vol pt. (The previous COS pricer failed this by 0.7-3.7 vol pts at nu 0.5-1; the test it replaced compared COS with itself at higher N.)"""
    from tests.reference import lewis_vg_otm
    from src.bs import implied_vol
    K = F * np.exp(np.array([-0.1, -0.05, -0.02, 0.03, 0.06, 0.1]))
    for p, d in [((0.12, 0.04, -0.25), 30), ((0.12, 0.04, -0.25), 7), ((0.15, 0.5, -0.8), 7), ((0.25, 1.0, -1.0), 7), ((0.25, 1.0, 0.3), 90), ((0.6, 0.3, 0.6), 14), ((0.1, 0.2, -1.5), 7), ((0.05, 0.005, -0.1), 7)]:
        T = d / 365; dfm = np.exp(-0.07 * T); pr = cos_price("vg", p, F, K, T, dfm); ref = np.array([lewis_vg_otm(p, F, k, T, dfm) for k in K])
        ok = ref > 0.3
        err = [abs(implied_vol(a, F, k, T, dfm, k >= F)[0] - implied_vol(b, F, k, T, dfm, k >= F)[0]) * 100 for a, b, k in zip(pr[ok], ref[ok], K[ok])]
        assert np.nanmax(err) < 0.02, (p, d, np.nanmax(err))


def test_vg_cos_crosscheck_agrees_with_the_mixture_where_cos_is_reliable():
    """Two independent algorithms agree when T/nu is large (smooth density); where T/nu is small COS is known to fail and is not used."""
    K = F * np.exp(np.linspace(-0.1, 0.08, 20)); T = 60 / 365; dfm = np.exp(-0.07 * T)
    for p in [(0.12, 0.04, -0.25), (0.15, 0.02, -0.5), (0.2, 0.05, 0.1)]:
        assert np.max(np.abs(cos_price("vg", p, F, K, T, dfm) - cos_price("vg_cos", p, F, K, T, dfm, N=2048))) < 0.05


def test_vg_moments_match_numerical_cumulants_of_the_characteristic_function():
    from scripts.phase4 import vg_moments
    from src.pricing import _cf_vg
    s, nu, th, t = 0.2, 0.05, -0.2, 1 / 12
    # cumulants of Z via finite differences of log CF at 0 (the martingale-drift term shifts only the mean, not skew/kurtosis)
    h = 0.02; u = np.arange(-3, 4) * h; lc = np.log(_cf_vg(u, t, (s, nu, th)))          # complex log CF; fit a degree-6 polynomial in (i u)
    coef = np.polynomial.polynomial.polyfit(u, lc, 6)
    from math import factorial
    kap = [coef[j] * factorial(j) / (1j) ** j for j in range(7)]                         # kappa_j = j! c_j / i^j
    k2, k3, k4 = kap[2].real, kap[3].real, kap[4].real
    sk, ku = vg_moments(s, nu, th, t)
    assert abs(sk - k3 / k2**1.5) < 2e-3 * max(1, abs(sk)) and abs(ku - k4 / k2**2) < 2e-2 * max(1, abs(ku))
