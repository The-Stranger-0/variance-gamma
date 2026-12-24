# Phase 4 notes: option pricing (does VG price NIFTY options better than Black-Scholes?)

Code: `src/pricing.py` (VG as a gamma mixture of Black prices, Merton by its exact series; COS only as a cross-check), `src/calibrate.py`, `scripts/phase4.py`, `scripts/phase4_exact_iv_check.py`, `scripts/phase4_global_check.py`, `scripts/phase4_pricer_check.py`, `scripts/phase4_q_vs_p.py`, `scripts/phase4_skew_decay.py`, `scripts/phase4_price_buckets.py`;
tests `tests/test_pricing.py`, `tests/test_calibrate.py`. Outputs `results/phase4_*.csv`, `results/phase4_log.txt`, `figures/p4_*.png`.
Revised twice after review. The second review found that the Black-Scholes benchmark had been fitted on the wrong error metric (see "What changed").

## Design
- **Universe:** 39,090 cleaned OTM quotes on the 741 (date, expiry) slices that passed the Phase 2 quality gate (>= 7 days, >= 8 quotes), 142 days, 5.2 expiries a day. Caveats: the gate and the
  parity/cross-strike filters use each day's own quotes (including day t+1 for the next-day test), and the gate uses SVI fit quality, which mildly favours the SVI benchmark. Day t+1's forward comes from
  parity on the same t+1 quotes that are being priced (standard); only model PARAMETERS are carried from day t.
- **Pricers:** VG is priced as a mixture of Black-76 prices over the gamma clock (conditional on the clock the log return is normal), integrated numerically in ln g; Merton by Merton's own Poisson-mixture-of-Black
  series. Neither needs a truncation interval. History: the first pricer used the COS expansion; the second review found its Merton version lost jump tails and the THIRD review found that its VG version (with a
  10-sd interval cap) was wrong by 0.7-3.7 vol pts at large nu and short maturity, and that my "<= 0.06 vol pt for nu up to 1" claim was false (the test compared COS with itself at higher N). That did not move the
  reported numbers (fitted nu was small: shared <= 0.084; the VG rows are unchanged to within 0.01 vol pt after the switch), but it did mean the searches over large nu were run on a mis-priced objective.
  Accuracy now: `scripts/phase4_pricer_check.py` compares the VG mixture with Lewis' Fourier integral (an independent algorithm, no truncation) on 1,930 admissible grid points (1,908 with a computable error; the Fourier reference itself warned of non-convergence at 60 of them, none of them the worst point) (sigma 0.02-1.2, nu 0.002-3,
  theta -4..1.5, 7-365 days, 6 strikes): median error 0.0000; inside the production calibration bounds (1,166 points) 99th percentile 0.015 and worst 0.084 vol pt; over the whole wider box worst 0.45 vol pt (sigma = 0.02, theta = -4, 365 days),
  so the wide-box searches are accurate to within about half a vol point even at the extreme corner.
  The Merton series matches Lewis' integral to < 0.001 INR including the corners (sigma_J = 0.8, lambda = 100 with tiny jumps); both are in the test suite. The COS versions are kept as `vg_cos` / `merton_cos` for cross-checks only.
  Other tests: VG vs direct density integration, put-call parity/martingale, nu -> 0 limit; calibration round-trips on synthetic VG and Merton surfaces (circular for the pricer, so the independent checks above carry the weight).
- **Objective:** VG and Merton minimise vega-weighted price errors (first-order equal to implied-vol errors). The reported metric is the exact IV difference. **Black-Scholes (flat and per expiry) minimises the exact IV
  error** (closed form: the mean market IV), so it is the best in-sample fit any one-vol (per expiry) model can achieve on the reported metric (that does not make it the best out-of-sample forecast).
- **Models:** BS flat (1), BS per expiry (E), VG shared across expiries (3), Merton shared (4), VG per expiry (3E), Merton per expiry (4E); plus a benchmark outside the plan, the SVI smile (the in-sample row is the
  same-day Phase 2 fit, an in-sample ceiling; the next-day row is yesterday's fit read at today's log-moneyness and converted with YESTERDAY's maturity: "sticky moneyness in vol terms", i.e. persistence).
- **Next-day test:** 141 pairs of consecutive trading days; 36 span 2-4 calendar days. T = calendar days/365 for every model (weekend variance accrual is not modelled).
- **Common sample:** every model gives a valid IV on all 39,090 in-sample and 38,269 out-of-sample quotes.

## Results: IV RMSE in vol points (all 142 days)
| | same day | next day | next day, calm regime only* |
|---|---|---|---|
| BS flat | 3.86 | 4.08 | 3.96 |
| BS per expiry | 3.43 | 3.68 | 3.68 |
| VG shared (3) | 1.81 | **2.20** | 1.65 |
| Merton shared (4) | 1.61 | 2.08 | 1.40 |
| VG per expiry (3E) | 1.03 | 1.64 | 1.45 |
| Merton per expiry (4E) | 0.47 | 1.39 | 1.14 |
| SVI smile (same-day fit / yesterday's fit) | 0.27 | **1.40** | 1.15 |

*Calm regime = excluding the 21 days flagged as degenerate calibrations (below). **They are all in 3 May - 4 Jun 2024, the pre-election run-up, so this column is a regime selection (the hardest days for VG/Merton
removed), not a robustness check.** It cannot be used as the headline.

- **VG beats Black-Scholes, by 1.5 vol points next day against the best BS per expiry** (paired MSE test t = -4.9, Holm-adjusted p < 0.001), mostly because BS has no skew (market skew 3.1 vol pts, BS 0).
  In rupee price terms it does not: next-day price RMSE is 34.9 INR for VG vs 34.2 for BS per expiry (BS flat 50.3), because the IV-optimal BS also fits ATM prices well. By bucket (`results/phase4_price_by_*.csv`, `scripts/phase4_price_buckets.py`) next-day price RMSE: VG shared beats BS per expiry out to 30 days (6-14d: 21.1 vs 31.0 INR; 14-30d: 27.7 vs 32.4) but is clearly worse beyond (30-60d: 51.9 vs 38.1; 60d+: 48.8 vs 42.2), and by moneyness it is slightly better at the money (-2%..+2%: 44.8 vs 47.2) clearly worse at -6%..-2% (35.7 vs 23.2) and at +6%..+12% (21.7 vs 16.7), and better at +2%..+6% (33.4 vs 38.5): the term-structure failure shows in prices too.
- **VG shared loses to carrying yesterday's smile forward:** MSE diff +3.4, t = 3.1 (Holm p = 0.009). Merton per expiry and yesterday's smile are indistinguishable (t = -1.1).
- **VG vs Merton shared:** same day VG is worse (t = 5.9); next day, all days, t = 1.7 and Holm p = 0.19 (not significant). The calm-regime rows (t = 8.9 for Merton) must NOT be used as evidence here: the 21 excluded days are the days Merton's calibration hit a bound (all 21; VG on only 10), so the exclusion removes Merton's own failures and biases this comparison toward Merton (in the 8-day election window VG beat Merton on 7 of 8 days, descriptive). Write "no better than Merton", never "better" and never "clearly worse".
- **Multiple testing:** the family is the 18 all-days paired tests; Holm-adjusted p-values are in `results/phase4_paired.csv`. 15 remain significant at 5%; the three that do not are next-day VG vs Merton (shared, p = 0.19),
  next-day Merton shared vs the SVI benchmark (p = 0.060) and next-day Merton per expiry vs SVI (p = 0.27). The calm-regime and election-window rows are outside the family (ex-post selections). HAC t over days (5 lags) is a rough guide: days are autocorrelated and calibrations reuse the same quotes.
- **Skew by tenor** (IV(-4%) - IV(+4%), vol pts, in-sample; market / VG shared / Merton shared): 6-14d 3.42 / 4.27 / 3.47; 14-30d 3.38 / 3.19 / 2.17; 30-60d 2.84 / 2.01 / 1.39; 60d+ 2.29 / 1.30 / 0.95.
  The pooled 3.09 vs 2.87 hides a term-structure failure: one VG set overstates short-dated skew by ~0.85 and understates long-dated skew by ~1.0. The cause is the decay with maturity (`results/phase4_skew_decay.csv`, log-log fit over in-sample slices): the market skew falls like T^-0.18, shared VG like T^-0.61, shared Merton like T^-0.63 (per-expiry VG: T^-0.20). Merton shared has lower IV RMSE but the worse skew.
  Per-expiry VG reproduces skew at every tenor (bias <= 0.25 in-sample, <= 0.32 out of sample, worst at 6-14 days) with 3E parameters.
- **Calendar gaps:** next-day IV RMSE for consecutive days vs weekend/holiday gaps: VG shared 2.19 vs 2.25, BS per expiry 3.68 vs 3.68, but yesterday's SVI smile 1.29 vs 1.68. The persistence benchmark is
  therefore flattered by the 105 consecutive-day transitions (1.29, vs Merton per expiry 1.35); at weekend/holiday gaps it is worse than Merton per expiry (1.68 vs 1.48).
- **Election window (29 May - 7 Jun, 8 days; descriptive only, no inference):** next-day, VG shared is worse than BS per expiry (MSE diff +11.9; VG better on 3 of 8 days) and better than Merton shared (-2.9; 7 of 8 days).

## Degenerate calibrations
- Shared VG sits on a parameter bound on 7.0% of days, shared Merton on 14.8% (21 days in all; none stopped at the iteration limit). Per-expiry variants: VG on a bound on 4.9% of days (any expiry),
  Merton 17.6% (0.7% of days not converged); these per-expiry flags are reported but not used to exclude days. **All 21 shared-model days lie in 3 May - 4 Jun 2024** (21 of the 22 trading days in that span). All 21 are Merton bound hits; VG hit a bound on 10 of them.
- Is that an artefact of the bounds or of the optimiser? `scripts/phase4_global_check.py`, on all 21 days plus 8 random healthy days, both models (58 day-model fits, 42 on flagged days): (a) the local fit with wider bounds
  (1.7-3.3x the production ranges: VG sigma [0.01, 2], nu [0.001, 3], theta [-4, 2]; Merton lambda up to 100, muJ [-1.5, 1], sigma_J up to 2), (b) 30 Sobol-random starts over the wide box, (c) differential evolution
  (300 generations, population seeded with the production solution). **None finds a materially better fit:** the best improves on production by at most 0.025 vol pt of linearised IV RMSE (flagged days: median 0.001,
  mean 0.004; all 58: median 0.0001, mean 0.003), and DE agrees with the wide-bound local fit to within 0.005 in all 58. Caveat: the three are not independent confirmations (DE is seeded with the production solution;
  the multistart is reported as the best of itself and the wide local fit, so it cannot come out worse), but a global optimiser that matches the local fit everywhere is the expected pattern when the local fit is already optimal.
  Fitted RMSE on flagged days is 3.4 vol pts on average against ~1 on healthy days.
  Where the wide-bound solutions go: 30 of the 42 flagged-day DE solutions lie strictly outside the production box (0 of 16 healthy-day solutions), e.g. Merton lambda 50-100 with tiny jumps, VG theta = -4, and fit no better. That is the
  signature of a flat valley (many parameter sets give the same surface), shown qualitatively, e.g. 3 May Merton: lambda = 30 gives 2.216, lambda = 56 gives 2.213; I did not map the valleys.
- So the degenerate fits are limits of the shared one-parameter-set model on days when the term structure was inverted (e.g. 4 June: 9-day IV about 35%, 51-day about 20%), not optimiser failures. Not shown: that no parameters in an even wider box would fit better: 24 of the 42 flagged-day wide-box solutions (19 Merton, 5 VG) end on a bound of the wide box itself (e.g. lambda = 100, theta = -4).

## Exact-IV objective check (`scripts/phase4_exact_iv_check.py`)
Refitting shared VG / Merton by minimising the EXACT implied-vol error instead of the vega-weighted price error (25 days: 14 healthy random + 11 flagged), same-day IV RMSE:
VG healthy days 1.31 -> 1.16 (mean gain 0.16, max 0.45), Merton healthy 0.94 -> 0.91; flagged days VG 3.76 -> 3.60, Merton 3.76 -> 3.58. The production VG numbers above are therefore
at least ~0.15 vol pt (~10%) pessimistic in-sample (the refit is same-day only and started from the production solution, so this is a lower bound; the effect on next-day numbers was not measured). On healthy days VG gains more than Merton (0.16 vs 0.04; on the flagged days Merton gains slightly more, 0.18 vs 0.16), which narrows VG's in-sample deficit to Merton from ~0.37 to ~0.25 vol pt without removing it, and widens the gap to BS slightly.

## Q vs P parameters (descriptive; no risk-premium claim) `results/phase4_q_vs_p.csv`
Phase 3's daily VG fit converted to annual units (sigma*sqrt(252), nu/252, theta*252): sigma 20.7%, nu 0.0042, theta -0.107; implied 1-month skewness -0.02 and excess kurtosis 0.15. Calibrated Q (median of daily fits,
Mar-Sep 2024): sigma 12.4%, nu 0.036, theta -0.246; 1-month skewness -0.66, excess kurtosis 1.59. Parameters cannot be compared one at a time (skewness depends on theta, nu and sigma together). P is 2007-2019, Q is
Mar-Sep 2024, and P's daily nu absorbs volatility-clustering kurtosis, so differences mix periods and misspecification.

## What changed after the second review
1. BS benchmark fitted on the vega-weighted price error overstated its IV error (same day: BS per expiry 4.22 -> 3.43, BS flat 4.30 -> 3.86; next day 4.37 -> 3.68). VG's next-day advantage over BS fell from 2.2 to 1.5 vol pts.
2. "Excluding degenerate days" relabelled as a calm-regime result. 3. Global-optimiser evidence redone with wider bounds and a properly seeded search (the first version used the same bounds, a weak DE that I
mis-scaled by sqrt(2), and only the first 12 flagged days). 4. Merton priced by its exact series. 5. Tests rewritten (real Merton recovery, skew table with built-in skews, parity on real quotes, Phase 5 functions).
After the third review: 6. VG priced as a gamma mixture, accuracy claim retracted and re-measured against an independent integral; 7. the calm-regime rows removed from the Holm family and from the VG-vs-Merton argument;
8. skew table numbers, global-check counts and the skew-decay statement corrected to match the result files; 9. downloader no longer writes partial data; Phase 5 primary null made explicit.

## Remaining caveats
- Closing prices, no bid/ask: errors below ~0.2 vol point are inside noise. The 2-year yield as the rate proxy is untested.
- Parameters per day are not smoothed; calibration noise is part of the next-day error.
