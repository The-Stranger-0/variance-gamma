# Phase 5 notes: event study (the one extension)

Code `scripts/phase5.py` (tests `tests/test_phase5.py`); outputs `results/phase5_events.csv`, `results/phase5_groups.csv`, `figures/p5_event_paths.png`, `figures/p5_events_timeline.png`.
Revised after the second review (null definition, placebo, p-values, wording).

## Design
- **Series:** 30-day constant-maturity ATM IV (Phase 2, interpolated in total variance) and 30-day constant-maturity SVI skew IV(k=-4%) - IV(k=+4%) (linear in days between the two bracketing
  expiries; no extrapolation), 142 trading days Mar-Sep 2024. India VIX and NIFTY returns are cross-checks. Returns are measured between consecutive *options* dates, so the special Saturday sessions
  (2 Mar, 18 May), which the options file lacks, do not misalign IV changes and returns.
- **Events (all 5 dates verified to be trading days; the script raises if one is not):** RBI policy 5 Apr, 7 Jun, 8 Aug 2024 (3); Union Budget 23 Jul (1); election result 4 Jun (1). The dates are from my
  knowledge of the 2024 calendars, not fetched from an official source; the reviewer independently confirmed them. Announcements come in market hours, so the event-day close-to-close change contains them.
- **Monthly expiries are NOT tested.** The earlier version used them as a "placebo", but the 30-day series only contains slices with >= 7 days to expiry, so the expiring contract is gone from it a week
  before expiry and "no expiry effect" was true by construction. The tests cannot say anything about expiry-day effects.
- **Null:** 126 trading days with no event within +-1 trading day; mean change +0.08, sd 0.85 vol pts. The null is NOT homogeneous: sd of daily dIV by month is Mar 0.58, Apr 0.49, May 1.11, Jun 0.63,
  Jul 0.47, Aug 1.37, Sep 0.69 (two spikes, 7 May and 5 Aug, drive the pooled sd). So each event is ranked against both the GLOBAL null and a LOCAL null (non-event days within +-20 trading days).
- **Statistic:** exact two-sided rank p = (1 + #null days with |change| >= |event change|) / (1 + n_null). No normality assumed (z-scores are in the CSV only as a scale). PRIMARY tests: event-day dIV
  for the 3 event types against the GLOBAL null (chosen as the primary after I had seen both sets of p-values, so not pre-specified; the election passes only under it), Bonferroni threshold 0.05/3 = 0.017. The LOCAL null is a regime sensitivity check, not a second chance: it cannot reach the threshold.
  (I argue above that the global null is imperfect because null volatility varies by month; the honest reading is that the election passes under the global null and is unusual under the local null, p = 0.028.) Skew, VIX, run-up and next-day moves are descriptive. A local null of ~36 days cannot give a p below 0.028, so it cannot pass Bonferroni by construction.

## Results (vol points; "p" = rank p, global / local null)
| Event | n | event-day dIV | p | passes Bonferroni? | what else |
|---|---|---|---|---|---|
| Election result 4 Jun | 1 | +5.60 (then -8.01 next day) | 0.008 / 0.028 | global yes, local cannot | NIFTY -6.1% that day, India VIX +5.8, skew +2.0. IV and realised move cannot be separated with one event. |
| Union Budget 23 Jul | 1 | -2.22 (then -1.30) | 0.024 / 0.056 | **no** | NIFTY -0.12% close-to-close; VIX -2.7; skew -0.3; run-up over the previous 5 days only 86th percentile (ordinary). |
| RBI policy | 3 | -0.09, +0.29, +0.56 (mean |dIV| 0.31 vs null 0.58) | 0.82 / 0.80 | no | no detectable effect; low power for effects below ~1 vol pt. |

## What this supports and what it does not
- Election day: a large IV jump on a very large realised move; this is the one clearly unusual day, and an obvious cause, not a discovery.
- Budget day: the IV fall (-2.2) is unusual against the global null (3rd most extreme of 127 days) but does not survive Bonferroni, and is less extreme against the local null. At most "suggestive of an
  event-vol drop once uncertainty resolved", from one event. Two caveats: (i) the close-to-close return hides the intraday path (my recollection is a sharp intraday fall and recovery on the capital-gains
  announcement; this repo has no intraday data, so I cannot verify it), (ii) the day after, the bracketing expiries changed from 22/37 to 29/36 days, so the next-day -1.30 is partly an artefact of which expiries
  bracket 30 days, not only news. The event-day bracket is the same as the day before (23/38 -> 22/37).
- RBI: on two of the three event days the bracketing expiries for the 30-day point changed on the event day itself (7 Jun: 21/49 -> 27/48 days; 8 Aug: 29/50 -> 21/49), which can move the series without news (printed in `phase5_events.csv`). Three events and a noisy series cannot detect effects below about a vol point; "no detectable effect" is not "no effect". The large moves on the days before 7 Jun (-1.5) and 8 Aug (-2.3) are the decay
  after the election spike and the 5 Aug sell-off (the series is confounded by neighbouring shocks).
- Variance leaving the 30-day window after an event is the "crush" itself, not an artefact; the artefact to watch for is the bracketing expiries changing (printed per event in `phase5_events.csv`).
- Not done: volatility risk premium (implied minus realised variance) and delta-hedged straddle P&L (the plan asks for one extension only).
