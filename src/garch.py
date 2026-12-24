"""GARCH(1,1) with Student-t innovations: r_t = mu + e_t, e_t = s_t * z_t, s_t^2 = omega + alpha e_{t-1}^2 + beta s_{t-1}^2.
Fitted on the TRAIN window only (via the `arch` package). Out-of-sample log-likelihood comes from our OWN explicit recursion run
with the frozen train parameters, so that s_t provably depends only on data before t (each test density is a genuine
one-step-ahead forecast). Using our own recursion keeps the no-look-ahead property explicit and testable (tests/test_phase3.py perturbs future observations).
In an exploratory synthetic check, arch's `fix()` start-up variance appeared to change when later observations changed; on the real NIFTY
data `fix()` gives the same test log-likelihood as our recursion (to 2e-5), so this choice did not change any result.
The initial variance is the exponentially-weighted mean of the first 75 squared residuals (arch's convention); this start-up window must
lie inside the TRAIN window (asserted in scripts/phase3.py) so it is not look-ahead for the test period."""
import numpy as np
from arch import arch_model
from scipy import stats


def fit_garch(r_train):
    res = arch_model(r_train, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", options=dict(maxiter=2000))
    return res.params  # mu, omega, alpha[1], beta[1], nu


def garch_filter(r, params, n_init=75):
    e = np.asarray(r, float) - params["mu"]
    tau = min(n_init, len(e)); w = 0.94 ** np.arange(tau); w /= w.sum()
    s2 = np.empty(len(e)); s2[0] = np.sum(w * e[:tau] ** 2)
    for t in range(1, len(e)):
        s2[t] = params["omega"] + params["alpha[1]"] * e[t - 1] ** 2 + params["beta[1]"] * s2[t - 1]
    return e, np.sqrt(s2)


def garch_logpdf_all(r_all, params):
    """Per-observation predictive log density over the whole series with frozen params. Returns (logpdf, standardised residuals)."""
    nu = params["nu"]; e, s = garch_filter(r_all, params)
    z = e / s; scale = np.sqrt((nu - 2) / nu)             # t standardised to unit variance
    return stats.t.logpdf(z / scale, nu) - np.log(scale) - np.log(s), z
