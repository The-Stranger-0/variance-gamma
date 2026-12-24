"""Accuracy of the VG production pricer (gamma mixture of Black prices, src/pricing.py) against the independent Lewis (2001) Fourier integral (tests/reference.py)
over a grid spanning the production calibration bounds AND the wider box of phase4_global_check.py (nu up to 3, theta -4..1.5 where admissible), 7-365 days, 6 strikes in [-10%, +10%].
Error = implied-vol difference in vol points on OTM quotes priced above 0.3 INR. Writes results/phase4_pricer_check.csv."""
import sys; sys.path.insert(0, ".")
import itertools, warnings
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from src.pricing import cos_price
from src.bs import implied_vol
from tests.reference import lewis_vg_otm
F = 22500.0; K = F * np.exp(np.array([-0.1, -0.05, -0.02, 0.03, 0.06, 0.1]))


def one(a):
    s, nu, th, d = a
    if 1 - th * nu - 0.5 * s**2 * nu <= 1e-6: return None
    p = (s, nu, th); T = d / 365; df = np.exp(-0.07 * T); pr = cos_price("vg", p, F, K, T, df)
    with warnings.catch_warnings(record=True) as w:                      # QUADPACK warns when the reference integral did not converge to its tolerance: record it, do not hide it
        warnings.simplefilter("always"); ref = np.array([lewis_vg_otm(p, F, k, T, df) for k in K])
    ok = ref > 0.3
    e = [abs(implied_vol(x, F, k, T, df, k >= F)[0] - implied_vol(y, F, k, T, df, k >= F)[0]) * 100 for x, y, k in zip(pr[ok], ref[ok], K[ok])]
    return dict(sigma=s, nu=nu, theta=th, days=d, err_vol_pts=np.nanmax(e) if e else np.nan, reference_warned=len(w) > 0)


if __name__ == "__main__":
    grid = list(itertools.product([0.02, 0.05, 0.12, 0.25, 0.6, 1.2], [0.002, 0.005, 0.03, 0.1, 0.2, 0.3, 0.6, 1.0, 1.5, 3.0], [-4.0, -1.5, -0.5, -0.1, 0.3, 0.6, 1.5], [7, 14, 30, 90, 365]))
    with ProcessPoolExecutor(8) as ex: rows = [r for r in ex.map(one, grid, chunksize=20) if r]
    g_all = pd.DataFrame(rows); g = g_all.dropna(subset=["err_vol_pts"]); print(f"{len(g_all)} admissible grid points, {len(g)} with a computable error (the rest have no OTM quote above 0.3 INR / no invertible IV), {int(g.reference_warned.sum())} where the reference integral warned"); g.to_csv("results/phase4_pricer_check.csv", index=False)
    print(len(g), "grid points with a computable error; error (vol pts): median %.5f, 99%% %.4f, max %.4f" % (g.err_vol_pts.median(), g.err_vol_pts.quantile(.99), g.err_vol_pts.max()))
    prod = g[(g.nu >= 0.005) & (g.nu <= 1.5) & (g.theta >= -1.5) & (g.theta <= 0.6) & (g.sigma >= 0.02) & (g.sigma <= 1.2)]
    print("within the production calibration bounds (sigma 0.02-1.2, nu 0.005-1.5, theta -1.5..0.6): %d points, 99%% %.4f, max %.4f" % (len(prod), prod.err_vol_pts.quantile(.99), prod.err_vol_pts.max()))
    print("worst error excluding points where the reference warned: %.4f" % g[~g.reference_warned].err_vol_pts.max())
    print(g.sort_values("err_vol_pts", ascending=False).head(8).round(4).to_string(index=False))
