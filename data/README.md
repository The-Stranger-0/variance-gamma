# Data

| File (data/raw/) | Source | How to get it | Used in |
|---|---|---|---|
| `nifty_options.csv.gz` | NSE F&O end-of-day "UDiFF" bhavcopy, NIFTY index options only, 2024-03-01..2024-09-30 (142 trading days, 225,119 rows) | `py data/download_all.py` (public NSE archive) | Phases 1-5 |
| `indiavix_yf.csv` | Yahoo Finance `^INDIAVIX` | `py data/download_all.py` | cross-check in Phases 2 and 5 |
| `nifty_px_last.csv` | Bloomberg `NIFTY Index PX_LAST`, 2007-2026 | **licensed; not downloadable** (see below) | Phase 3 returns, Phase 5 returns |
| `gsec2y_px_last.csv` | Bloomberg `GTINR2Y Govt PX_LAST` (2-year India G-sec yield, percent) | **licensed; not downloadable** | risk-free proxy: the discount factor in Phases 1, 2 and 4 |
| `nifty_yf.csv` | Yahoo Finance `^NSEI` | `py data/download_all.py` | optional free substitute for the Bloomberg NIFTY close (not used by default) |

## What the Bloomberg inputs are and are not
The two Bloomberg files are one-column CSVs (`date,value`) extracted from the licensed export that was attached to the project
(`Market Crash Modeling - Alternative Data/.../Bloomberg/{equity_emerging,bonds_emerging_2y}.csv`). `src/clean.py` creates them automatically
from that export if it is present; otherwise supply them yourself. They are git-ignored on purpose (licence), as are all downloaded inputs and `results/phase5_events.csv` (it holds daily NIFTY returns). Result tables and figures derived from the series (`results/`, `figures/`) are git-ignored too; only summary findings are quoted in the README and notes.
- **NIFTY close**: Yahoo's `^NSEI` is a free substitute for the daily returns used in Phase 3 (not byte-identical to Bloomberg; the Phase 3 numbers were produced with Bloomberg).
- **2-year yield**: no free equivalent is wired in. The yield only sets the discount factor (and so the forward through put-call parity, which absorbs it); the sensitivity of the results to
  this choice has NOT been tested, and the data cannot settle it: the cross-strike slope of C - P in the quotes (median |slope| about 0.99) is too noisy over these maturities to tell the 2-year-yield discount factor from df = 1. The 91-day T-bill would be the textbook proxy for these maturities.

## Cleaning conventions (src/clean.py)
`ClsPric` (closing price) is used; the bhavcopy has no bid/ask, so "price" is a last-traded close and can be stale for illiquid strikes. T = calendar days/365. The special Saturday sessions
(2 Mar and 18 May 2024) are not in the options file: the downloader walks business days only.
