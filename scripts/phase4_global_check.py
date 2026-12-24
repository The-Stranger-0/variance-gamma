"""Are the 'degenerate' shared VG / Merton calibrations (parameters on a bound) an artefact of the BOUNDS, of the local optimiser, or genuine model limits?

For every flagged day (shared VG or Merton on a bound) plus a random sample of healthy days, three fits of the vega-weighted objective (reported as the
linearised IV-RMSE in vol points, the number the optimiser minimises):
  local   : the production fit (3 starts, least_squares, standard bounds)
  wide    : the same local fit with much WIDER bounds, started from the production solution and the production starts
  multistart30 : 30 Sobol-random starts over the wide box, each a local fit
  de_wide : differential evolution (a global optimiser) with the wide bounds, population seeded with the production solution
If wide/de_wide are no better than local, the bounds and the optimiser are not the problem. If they are, the 'degenerate' days are bound artefacts, and the
wide-bound parameters show how extreme the model must go to fit (sigJ > 1 or lambda ~ 100 is not an economically meaningful jump process).
Wide bounds: VG sigma [0.01,2] nu [0.001,3] theta [-4,2]; Merton sigma [0.01,2] lam [0.01,100] muJ [-1.5,1] sigJ [0.001,2]. (Merton is priced by its exact series and VG by the gamma mixture, so
both are accurate across the wide box: VG within 0.08 vol pt inside the production box and up to 0.45 vol pt at the extreme corner sigma = 0.02, theta = -4, 365 days, see phase4_pricer_check.py.)
CAVEAT: many wide-box solutions end ON a bound of the wide box, so this shows the fit does not improve inside a 1.7-3.3x wider box, nothing about even wider ones."""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import differential_evolution, least_squares
from scipy.stats import qmc
from src.calibrate import group_quotes, fit_full, _resid, _valid, _starts

WIDE = {"vg": ([0.01, 0.001, -4.0], [2.0, 3.0, 2.0]), "merton": ([0.01, 0.01, -1.5, 0.001], [2.0, 100.0, 1.0, 2.0])}


def job(args):
    d, g, model = args
    qs = list(group_quotes(g).values()); n = sum(len(q["K"]) for q in qs); lo, hi = WIDE[model]
    x, rmse, diag = fit_full(model, qs)
    rm = lambda c: float(np.sqrt(2 * c / n)) * 100
    best = None
    atm = float(np.median(np.concatenate([q["iv"] for q in qs])))
    for s0 in [list(x)] + _starts(model, atm):
        x0 = np.clip(s0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        if not _valid(model, x0): continue
        try: r = least_squares(lambda p: _resid(model, p, qs), x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.05), max_nfev=300)
        except (ValueError, FloatingPointError): continue
        if best is None or r.cost < best.cost: best = r
    obj = lambda p: float(np.sum(_resid(model, p, qs) ** 2)) if _valid(model, p) else 1e9
    # (a) 30 random-start local fits over the wide box (a first version with DE alone, maxiter 80, converged WORSE than the local fit, so it proved nothing)
    sob = qmc.Sobol(len(lo), seed=3).random(32); starts = np.array(lo) + sob * (np.array(hi) - np.array(lo)); ms = best.cost
    for s0 in starts[:30]:
        if not _valid(model, s0): continue
        try: r = least_squares(lambda p: _resid(model, p, qs), s0, bounds=(lo, hi), x_scale=np.maximum(np.abs(s0), 0.05), max_nfev=200)
        except (ValueError, FloatingPointError): continue
        ms = min(ms, r.cost)
    # (b) differential evolution on the wide box, population seeded with a Sobol design AND the production solution, 300 generations
    npop = 15 * len(lo); init = np.vstack([np.array(lo) + qmc.Sobol(len(lo), seed=5).random(64)[:npop - 1] * (np.array(hi) - np.array(lo)), np.clip(x, np.array(lo) + 1e-6, np.array(hi) - 1e-6)])
    de = differential_evolution(obj, list(zip(lo, hi)), maxiter=300, popsize=15, init=init, seed=1, tol=1e-10, polish=True)
    return dict(date=d, model=model, local_rmse_pts=rmse * 100, wide_local_rmse_pts=rm(best.cost), multistart30_rmse_pts=rm(ms), de_wide_rmse_pts=rm(de.fun / 2), local_on_bound=diag["on_bound"],
                local_params=np.round(x, 3).tolist(), wide_params=np.round(best.x, 3).tolist(), de_wide_params=np.round(de.x, 3).tolist())


if __name__ == "__main__":
    from scripts.phase4 import load_universe
    o, _ = load_universe(); fl = pd.read_csv("results/phase4_calibration_flags.csv", index_col=0, parse_dates=True)
    bad = list(fl.index[fl.bad_shared]); good = list(fl.index[~fl.bad_shared]); rng = np.random.default_rng(0)
    days = bad + [good[i] for i in sorted(rng.choice(len(good), 8, replace=False))]
    jobs = [(d, o[o.date == d], m) for d in days for m in ("vg", "merton")]
    with ProcessPoolExecutor(12) as ex: res = pd.DataFrame(list(ex.map(job, jobs, chunksize=1)))
    res["best_global_gain_pts"] = res.local_rmse_pts - res[["wide_local_rmse_pts", "multistart30_rmse_pts", "de_wide_rmse_pts"]].min(axis=1)
    res["flagged_degenerate"] = res.date.isin(bad); res["date"] = res["date"].dt.date
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(res.drop(columns=["local_params", "wide_params"]).round(3).to_string(index=False)); res.to_csv("results/phase4_global_check.csv", index=False)
    for flag in (True, False):
        s = res[res.flagged_degenerate == flag]
        print(f"\nflagged={flag}: {len(s)} day-model fits; best global fit improves on production by median {s.best_global_gain_pts.median():.3f}, mean {s.best_global_gain_pts.mean():.3f}, max {s.best_global_gain_pts.max():.3f} vol pts (linearised objective); "
              f">0.05 pts on {(s.best_global_gain_pts > 0.05).sum()}")
