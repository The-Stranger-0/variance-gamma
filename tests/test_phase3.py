import sys; sys.path.insert(0, ".")
import numpy as np
from src.return_models import MODELS, sample, vg_logpdf, merton_logpdf, student_logpdf, normal_logpdf
from src.garch import fit_garch, garch_logpdf_all

X = np.linspace(-60, 60, 1_000_001)


def test_densities_integrate_to_one():
    for lp, p in [(vg_logpdf, (0.03, 1.0, -0.1, 0.5)), (merton_logpdf, (0.05, 0.8, 0.1, -0.5, 3.0)), (student_logpdf, (0, 1, 4)), (normal_logpdf, (0, 1))]:
        assert abs(np.trapezoid(np.exp(lp(X, p)), X) - 1) < 1e-3


def test_vg_moments_match_simulation_and_formula():
    mu, s, th, nu = 0.03, 1.0, -0.1, 0.5
    xs = sample("vg", (mu, s, th, nu), 1_500_000, np.random.default_rng(0))
    assert abs(xs.mean() - (mu + th)) < 5e-3 and abs(xs.var() - (s**2 + th**2 * nu)) < 1e-2
    # the analytic density must agree with the simulated histogram
    h, e = np.histogram(xs, bins=np.linspace(-4, 4, 41), density=True); c = (e[1:] + e[:-1]) / 2
    assert np.max(np.abs(h - np.exp(vg_logpdf(c, (mu, s, th, nu))))) < 0.02


def test_vg_tends_to_normal_as_nu_shrinks():
    p = (0.0, 1.0, 0.0, 0.01); x = np.linspace(-4, 4, 80)   # even count: avoids x=0
    assert np.max(np.abs(np.exp(vg_logpdf(x, p)) - np.exp(normal_logpdf(x, (0, 1))))) < 2e-3


def test_mle_recovers_parameters():
    rng = np.random.default_rng(3)
    for name, p, tol in [("student", (0.05, 0.9, 4.0), [0.1, 0.1, 1.2]), ("vg", (0.05, 1.0, -0.1, 0.5), [0.15, 0.1, 0.15, 0.2])]:
        q = MODELS[name][0](sample(name, p, 5000, rng))
        assert np.all(np.abs(q - np.array(p)) < tol), (name, p, q)


def test_garch_has_no_lookahead():
    rng = np.random.default_rng(4); r = rng.standard_t(6, 1500) * 1.0
    gp = fit_garch(r[:1000]); full, _ = garch_logpdf_all(r, gp)
    r2 = r.copy(); r2[1200:] = 50.0                       # wreck the future
    changed, _ = garch_logpdf_all(r2, gp)
    assert np.allclose(full[:1200], changed[:1200])        # densities before the change are untouched => each depends on the past only


def test_garch_filter_matches_arch_fit_loglik_on_train():
    from arch import arch_model
    rng = np.random.default_rng(5); r = rng.standard_t(6, 1200)
    res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
    lp, _ = garch_logpdf_all(r, res.params)
    assert abs(lp.sum() - res.loglikelihood) < 1e-3 * abs(res.loglikelihood)


def test_vg_density_normalises_and_floor_inactive_below_nu2():
    import src.return_models as rm
    for nu in (1.06, 1.9):                                # bounded-density regime; nu>=2 has a spike that a grid cannot integrate
        p = (0.0, 1.0, -0.05, nu)
        assert abs(np.trapezoid(np.exp(vg_logpdf(X, p)), X) - 1) < 2e-3
    x = np.array([1e-6, 2e-3, 1e-2])                      # points around mu: at nu<2 the floor must not change the density
    a = vg_logpdf(x, (0.0, 1.0, 0.0, 1.06)); old = rm.VG_FLOOR; rm.VG_FLOOR = 1e-9; b = vg_logpdf(x, (0.0, 1.0, 0.0, 1.06)); rm.VG_FLOOR = old
    assert np.allclose(a[1:], b[1:]) and abs(a[0] - b[0]) < 0.05
