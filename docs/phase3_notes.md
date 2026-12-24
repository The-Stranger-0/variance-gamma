# Phase 3 notes: return-model comparison (NIFTY 50 daily log returns)

Data: NIFTY 50 closes (price index, no dividends) from the Bloomberg export in this folder, 2007-01-03..2026-05-21 (4,801 returns, percent).
Primary split: train 2007..2019 (n=3,215, includes 2008), test 2020-01-01..2026-05-21 (n=1,586, includes COVID). Alternative split (train to 2016) is a
robustness check but NOT independent evidence (its test window contains the whole primary test window, and the training windows overlap). Both split dates
are natural boundaries chosen before looking at results; there is no external record of that (no git history), so treat it as a statement, not proof.
Zero-return days (4) and weekend special sessions (20) are kept as ordinary days. Results: `results/phase3_*.csv`, `results/phase3_log.txt`, `figures/p3_qq.png`.

## Method choices
- Parameters are fitted by maximum likelihood on TRAIN only; test log-likelihood uses frozen parameters. AIC/BIC use train log-likelihood
  (GBM 2, t 3, VG 4, Merton 5, GARCH-t 5 parameters); the models are not nested in general so AIC/BIC are descriptive.
- GARCH test densities come from our own explicit recursion with frozen train parameters (one-step-ahead, past data only; test perturbs the future). Its start-up
  variance uses the first 75 observations, inside train (asserted). It reproduces arch's train likelihood (rel. diff < 1e-6). arch's `fix()` gives the same test
  likelihood on this data; an exploratory synthetic check had suggested its start-up variance can depend on later data, so we avoided it, but no result changed.
- Paired test: mean difference in daily log score, Newey-West (10 lags) standard error. VG vs Student-t, VG vs Merton and GARCH vs VG are valid
  fixed-window comparisons of non-nested forecasts. "HAC t vs GBM" is descriptive only (GBM is nested in the others; the t distribution is not standard
  normal for nested models with estimated parameters) and no multiple-testing correction is applied (~8 tests x 2 splits).
- A rolling expanding-window version (refit every 1 January, score that year) is reported to separate "better shape" from "frozen train-period volatility
  level": the ranking is unchanged (VG - Student-t -0.019/day, t=-3.4; VG - Merton -0.010, t=-2.6; GARCH-t - VG +0.111, t=5.6).

## What the numbers support (primary split)
- VG beats GBM, but so does everything; Student-t beats GBM by more (418 vs 407 train log-likelihood points) with one fewer parameter. The "329 points" in the original
  project is NOT comparable to our 407 (different window and sample size; the gap grows with n; out of sample the VG-GBM margin is 263 points).
- **VG loses to Student-t robustly** (paired t between -3.2 and -4.1 across: all days, excluding 2020, excluding the 10 most influential days, both splits, rolling refit).
- **VG vs Merton is not robust**: t=-2.65 (all days), -2.0 (excluding 2020 or the 10 most influential days), and in the alt split -1.35 (all days), -0.84 (excluding 2020) and -1.42 (excluding the 10 most influential days), i.e. -0.84 to -2.65 overall. Say "VG is no better than Merton", not "VG loses".
- **GARCH-t beats all iid models** (t=5.6 to 15 vs VG across checks): volatility clustering matters more than tail shape.
- Tail coverage (test): every iid model over-covers (too few exceedances at 5%) because test volatility (1.15% daily) is below the train level (1.37%); this is
  the volatility-level effect, not tail shape. Kupiec p-values (ignoring clustering) are in the log. GARCH-t's 6.2% lower-5% exceedance has Kupiec p=0.03 (borderline).

## VG density, floor and kurtosis (corrected after review)
- The VG density is unbounded at mu only when nu >= 2 (gamma shape 1/nu <= 1/2). At the fitted nu=1.06 it is finite there (0.57); the `VG_FLOOR` guard is inactive and
  only protects the optimiser if it wanders to nu >= 2. The fitted mu lying within 1e-4..5e-4 of a data point is ordinary nearest-neighbour spacing, not a spike effect.
  The profile likelihood in nu is sharp (nu=1.2 costs 2.8 log-lik points; 0.9 costs 3.8).
- The exact VG excess kurtosis (including theta) at the fitted parameters is 3.18; the sample's 12.2 is driven by a handful of days (6.8 without 18 May 2009, 4.5 without the
  two largest days, 3.7 without five), and a Student-t with nu<4 has infinite population kurtosis, so kurtosis is not a clean target. The supported statement is narrower:
  VG's tails are exponential and the in-sample QQ plot / tail coverage show it missing the most extreme days relative to Student-t.
- Merton at daily frequency: lambda=0.34 jumps/day with sigma_J~1.9 vs diffusion sigma 0.76 is a scale mixture of normals, not "rare jumps".

## Limits
- Test period is one regime sequence (COVID, 2022, 2026); daily horizon only, which says little about 1-3 month option horizons (Phase 4).
- No leverage/asymmetric GARCH (GJR/EGARCH). Merton's optimiser: a reviewer's informal check found 30 random starts all reaching the same optimum (not reproduced by a script in this repo).
