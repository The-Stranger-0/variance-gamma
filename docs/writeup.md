# Implied Volatility Surface and Variance-Gamma Pricing on NIFTY 50 options: one-page write-up

**Question.** Do heavy-tailed Levy models (Variance Gamma, VG) describe NIFTY returns and option prices better than Black-Scholes (BS), and what does the implied-vol surface look like?
**Data.** NSE end-of-day option "bhavcopy" for NIFTY, 1 Mar-30 Sep 2024 (142 trading days; closing prices, no bid/ask), NIFTY daily closes 2007-2026 and a 2-year G-sec yield (Bloomberg export), India VIX.
**Code.** Python, 47 tests, every phase independently reviewed. Every number below comes from a script in the repo, except the history in the last paragraph (earlier-version figures that are not reproducible from the current code).

**1. Clean surface (Phase 2).** 225,119 option rows -> 43,607 usable implied vols after volume/open-interest/price filters, put-call-parity forwards and a static no-arbitrage filter. A 5-parameter SVI smile per (day, expiry)
fits to 0.18 vol points RMSE (741 slices). 30-day ATM IV has a 0.955 correlation with India VIX (ours is ~0.9 vol pt lower). Weak spots: 32% of fits have a parameter on a bound (the curve is robust, the parameters are not);
butterfly arbitrage is 0.7% inside the data range but 22% when the smile is extrapolated to +-15% moneyness.

**2. Returns (Phase 3).** Trained 2007-2019, tested 2020-2026. VG beats a normal, but a plain **Student-t beats VG** (paired t -3.2 to -4.1), VG is **no better than Merton** (t -0.8 to -2.7; Merton better in the primary all-days test) and **GARCH(1,1)-t beats everything**
(t 5.6 to 15 vs VG): volatility clustering matters more than the choice of tail shape. VG's fitted excess kurtosis is 3.2 against a sample 12.2 driven by a handful of days.

**3. Option pricing (Phase 4).** Each day I calibrated BS, VG and Merton to that day's prices (gamma-mixture / Poisson-mixture pricers checked against an independent Fourier integral) and priced the same day and the next day with frozen parameters. Next-day implied-vol RMSE (vol points):
BS per expiry 3.68, **VG (3 shared parameters) 2.20**, Merton shared 2.08, VG per expiry 1.64, Merton per expiry 1.39, and *yesterday's SVI smile 1.40*. VG clearly beats BS (paired t -4.9), but BS has no skew at all (market skew
3.1 vol pts), so this mostly confirms that a smile model beats a flat one. **VG shared loses to carrying yesterday's smile forward** (t 3.1) and is no better than Merton (t 1.7, Holm-adjusted p = 0.19).
One VG parameter set cannot fit the term structure of skew: it overstates 6-14 day skew (4.3 vs 3.4 vol pts) and understates 60-day+ skew (1.3 vs 2.3; its skew decays like T^-0.61, the market's like T^-0.18). On 21 days before the June 2024 election the shared Merton (and on 10 of them VG) hit parameter bounds
and wider bounds (1.7-3.3x), random restarts and a global optimiser found at most a 0.025 vol-point better fit; the wide-box solutions often sit on the wide box's own bounds, so this shows the shared models fit those days poorly rather than that no parameters could (see the notes).

**4. Event study (Phase 5, descriptive).** ATM IV rose 5.6 vol points on the election-result day (NIFTY -6.1%) and fell 2.2 on Budget day (rank p = 0.024 against the 126 non-event days, not significant after correcting for three tests);
RBI policy days show no detectable effect. One event of each kind: this is an illustration, not evidence of a pattern.

**What did not work / limits.** (i) VG did not beat the simplest competitors on either returns or options. (ii) A first Black-Scholes benchmark was fitted on the wrong error metric and overstated BS's error (by 0.4 for flat BS and about 0.8 for BS per expiry, vol points, same day; earlier-version figures not reproducible from the current code); fixed, and the
next-day gap to VG shrank from 2.2 to 1.5. (iii) SVI benchmark was first mis-scaled next-day (held variance, not vol, fixed). (iv) My COS pricer was inaccurate for Merton (lost jump tails) and, in a third review, for VG at large nu and short maturity (0.7-3.7 vol pts); both are now priced exactly (Poisson mixture / gamma mixture) and checked against an independent Fourier integral. It did not change the reported VG numbers (fitted nu was small). (v) Closing prices only, no bid/ask;
the 2-year yield as risk-free proxy is untested for sensitivity; a single 7-month sample; 18 paired tests are autocorrelated (HAC t-statistics are a rough guide). (vi) Expiry-day effects cannot be studied with the 30-day series.
