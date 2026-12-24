"""Does minimising the EXACT implied-vol error (instead of the vega-weighted price error) change the VG / Merton results?
For a stratified sample of days (the flagged degenerate days plus random healthy ones), refit the shared VG and Merton starting from the production solution, minimising
sum (IV_model - IV_market)^2 with a Brent inversion inside the objective (slow, hence a sample), and compare the reported-metric IV RMSE before and after."""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pickle; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
from src.calibrate import group_quotes, model_prices, to_iv, BOUNDS, _valid, N_CAL


def iv_resid(model, p, qs):
    if not _valid(model, p): return np.full(sum(len(q["K"]) for q in qs), 0.5)
    r = np.concatenate([to_iv(model_prices(model, p, q, N_CAL), q) - q["iv"] for q in qs]); r[~np.isfinite(r)] = 0.5; return r


def job(args):
    d, g, model, x0 = args
    qs = list(group_quotes(g).values()); lo, hi = BOUNDS[model]
    before = float(np.sqrt(np.mean(iv_resid(model, x0, qs) ** 2))) * 100
    r = least_squares(lambda p: iv_resid(model, p, qs), x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.05), max_nfev=60)
    return dict(date=d.date(), model=model, iv_rmse_vega_obj_fit=before, iv_rmse_exact_obj_fit=float(np.sqrt(np.mean(r.fun ** 2))) * 100, params_before=np.round(x0, 3).tolist(), params_after=np.round(r.x, 3).tolist())


if __name__ == "__main__":
    from scripts.phase4 import load_universe
    o, _ = load_universe(); res = pickle.load(open("results/phase4_params.pkl", "rb")); cal = {d: p for d, p, _, _ in res}
    fl = pd.read_csv("results/phase4_calibration_flags.csv", index_col=0, parse_dates=True)
    bad = list(fl.index[fl.bad_shared]); good = list(fl.index[~fl.bad_shared]); rng = np.random.default_rng(1)
    days = bad[::2] + [good[i] for i in sorted(rng.choice(len(good), 14, replace=False))]
    jobs = [(d, o[o.date == d], m, np.array(list(cal[d][m].values())[0])) for d in days for m in ("vg", "merton")]
    with ProcessPoolExecutor(12) as ex: out = pd.DataFrame(list(ex.map(job, jobs, chunksize=1)))
    out["flagged"] = pd.to_datetime(out.date).isin(bad); out["gain_pts"] = out.iv_rmse_vega_obj_fit - out.iv_rmse_exact_obj_fit
    pd.set_option("display.width", 250); print(out.drop(columns=["params_before", "params_after"]).round(3).to_string(index=False)); out.to_csv("results/phase4_exact_iv_check.csv", index=False)
    for m in ("vg", "merton"):
        for fl_ in (False, True):
            s = out[(out.model == m) & (out.flagged == fl_)]; print(f"{m} flagged={fl_}: n={len(s)}, mean IV RMSE {s.iv_rmse_vega_obj_fit.mean():.3f} -> {s.iv_rmse_exact_obj_fit.mean():.3f} vol pts (mean gain {s.gain_pts.mean():.3f}, max {s.gain_pts.max():.3f})")
