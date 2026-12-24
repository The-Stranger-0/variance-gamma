# Phase 2 notes: choices, limitations, and what changed after two reviews

## Data choices
- **Price = `ClsPric`** (no bid/ask in the bhavcopy, so noise cannot be judged against a spread). It equals the exchange settlement price in ~80% of traded rows; mismatches are mainly
  illiquid rows removed by the volume filter. Zero-volume rows carry a stale previous close and are dropped. Volume is in contracts (1 lot = 25 units in 2024).
- **Time to expiry** = calendar days / 365, trade-date close to expiry date (both 15:30 IST); not trading-time adjusted, so short weekly options carry extra calendar variance.
- **Risk-free rate** = 2y G-sec yield (`GTINR2Y`), not the 91-day T-bill the plan specified (not available offline; FRED blocks scripts). Continuously compounded, forward-filled.
  It affects only the discount factor because the forward comes from put-call parity (small effect).
- **Forward** per (date, expiry): median of K + (C-P)/DF over strikes with both legs within 4% of spot; pairs more than 0.2% off the median are dropped (only 98 quotes, so this filter is
  almost inert) and >=3 clean pairs are required. IVs use the same quotes as the forward, so call/put agreement near ATM is partly by construction. Implied dividend yield: median 0.9%,
  range -15% to +9.5% (option closes are not synchronous with the index close), so individual forwards are noisy.
- **OTM leg only** (puts below F, calls above): a design choice, not a quality filter.

## Filters are judgement, not estimates
`min_volume=50`, `min_price=1`, `parity_tol=0.2%`, cross-strike tolerance (0.5 INR + 2% of price; iterated to a fixed point; a monotonicity break removes the higher-strike quote even if the lower one
was the stale one), `|k|<=0.12`, `>=3 days` were chosen after looking at the data. `results/phase2_sensitivity.csv` re-runs the pipeline under alternatives. Cross-strike checks are applied to the OTM legs
actually used (on ITM closes they flag 27% of quotes: last-trade prices a few rupees apart, harmless for IV). They remove 2,404 quotes (5.2% of OTM quotes).

## SVI fit: regularised, penalties tuned on the data
Plain bounded least squares gave degenerate fits (vertex shift m on its bound in 54% of slices). Now: IV-unit residuals, a penalty on negative Durrleman g over k in [-0.4, 0.4] (weight 0.05), a positivity
penalty, a ridge on m (0.02), bounds b<=1, |m|<=0.2, |rho|<=0.95, s<=0.5. These weights were chosen after seeing first-pass fits. Slices need >=8 quotes, k-span >=4%, >=7 days (63 of 808 dropped), and
must pass a **quality gate** added after review found a corrupt 14-quote slice (31 May, expiry 20 Jun) that passed every filter: RMSE > 1.0 vol pt or fitted skew off the market skew by > 1 vol pt
(4 slices dropped; listed in the log). The gate is crude and post-hoc (a first cut at 0.6 vol pts wrongly removed well-fitted 70-quote slices because RMSE rises with n).
**SVI parameters are weakly identified**: 32% of kept slices have a parameter on a bound (s at 0.5: 15%, rho at +-0.95: 9.7%, m: 6.1%, s at 0.01: 2.8%). Treat the fitted CURVE as the result, not the parameters;
Phase 4 does not use SVI parameters (it calibrates models to market quotes; SVI is only used as a persistence benchmark).
rho>0 in 62% of slices does not mean positive skew (with m != 0 the sign of rho is not the skew); the fitted IV(k=-4%) - IV(k=+4%) matches the market by tenor (3.07/3.24/2.80/2.32 vs 3.13/3.27/2.80/2.31).

## Arbitrage checks (SVI curves, independent per slice)
- **Butterfly (negative density):** 0.7% of slices inside their own data range, 22% within |k|<=0.15, 56% within |k|<=0.3. Making the penalty 10x or 100x stronger only moves the |k|<=0.3 figure to 54% / 53%
  (results/phase2_sensitivity.csv). So SVI here is a good *interpolator of observed IVs* but NOT a source of densities or extrapolated prices.
- **Calendar:** adjacent expiries only, compared on a 41-point grid over the overlap of the two slices' k-ranges (not "strikes with quotes in both"). 0.7% of 599 pairs fall by more than 0.5% of total
  variance (4 of 142 days; worst -10.7% of w). Depends on the filters (1.9% with min_volume=10) and weakly on the tolerance (0.8% at 0.1%, 0.5% at 2%). The earlier "43% of days" figure was a single corrupt slice.
  Enforcing both conditions jointly (e.g. SSVI) was out of scope.

## Fit quality (vol pts)
In-sample median RMSE 0.183 (it rises with the number of quotes: 0.10 for <=15, 0.26 for >60). **Hold-out** (refit leaving out every 4th interior strike), compared like for like on the same held-out points:
refit 0.185 vs full-fit 0.164 (median per-slice ratio 1.06, i.e. ~6-14% worse). This is an interpolation test on already-filtered data, and partly circular: the convexity filter removes exactly the points
a neighbour-based interpolation would miss (loosening it raises hold-out RMSE from 0.185 to 0.198). It shows SVI is not memorising; it does not show prediction.

## Sensitivity (all days; every row re-runs the full pipeline)
Median 30-day constant-maturity ATM IV is 12.7-12.9% in every variant; median SVI skew 3.16-3.30 vs market 3.23-3.27; butterfly (data range) 0.4-0.8%; hold-out RMSE 0.14-0.20; calendar violations 0.2-1.9%.
Not varied: the calendar tolerance beyond the three values above, MIN_QUOTES/MIN_DAYS/MIN_K_SPAN, the gate thresholds.

## ATM series and external validation
The ATM series is constant-maturity (linear in total variance between bracketing expiries, never extrapolated), which removes roll jumps; the 60-day line has gaps (27 May-4 Jun: no bracketing expiry) shown as gaps,
not as a straight line. **External check against NSE's India VIX** (`scripts/phase2_vix_check.py`, VIX via yfinance ^INDIAVIX): over 142 days the 30-day ATM IV correlates 0.955 with India VIX in levels and 0.936 in daily changes;
ours is 0.9 vol points lower on average (RMS gap 1.3; the VIX uses a variance-swap-style weighting across strikes, ours is at-the-money). Election window, ours vs VIX: 21.9/24.2 (30 May), 22.3/24.6 (31 May),
19.0/20.9 (3 Jun), 24.6/26.8 (4 Jun), 16.6/18.9 (5 Jun): same shape, drop on 3 June, spike on result day, crush next day. The early-August spike (17.9% on 5 Aug) is not Budget day (23 July); the cause was not investigated.
