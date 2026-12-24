# Implied Volatility Surface and Variance-Gamma Pricing: NIFTY 50 options

A one-day rebuild of a quant-internship project: clean NIFTY index-option data, fit an SVI implied-vol surface, compare return models (GBM, Student-t, GARCH-t, Merton, Variance Gamma),
and test whether VG prices options better than Black-Scholes. Each phase was audited independently, and every number below
comes from a script in this repo. **Headline: VG beats a flat-smile Black-Scholes but not a Student-t on returns, not Merton, and not "yesterday's smile" on options.** Read `docs/writeup.md` first (one page).

## Results

| Phase | Question | Result |
|---|---|---|
| 1 Data | Clean NSE bhavcopy -> implied vols | 225,119 rows -> 43,607 implied vols, 142 days, 741 (day, expiry) slices after the SVI quality gate |
| 2 Surface | SVI fit | RMSE 0.18 vol pts; hold-out 0.185 vs 0.164 full fit; skew 3.2 vs market 3.2; 30-day ATM IV vs India VIX: corr 0.955 (levels), 0.936 (changes); 32% of slices have an SVI parameter on a bound; butterfly violations 0.7% (data range) / 22% (+-15%) |
| 3 Returns | Which return model wins? | Train 2007-19, test 2020-26: GARCH-t > Student-t > Merton >= VG > GBM. VG vs Student-t t = -3.2..-4.1; VG vs Merton t = -0.8..-2.7 (Merton better in the primary all-days test, t = -2.65; not robust) |
| 4 Options | Calibrate daily, price next day (IV RMSE, vol pts) | BS per expiry 3.68, VG shared **2.20**, Merton shared 2.08, VG per expiry 1.64, Merton per expiry 1.39, yesterday's SVI smile **1.40** |
| 5 Events | ATM IV around RBI / Budget / election | Election +5.6 vol pts (NIFTY -6.1%); Budget -2.2 (rank p 0.024, not significant after correcting for 3 tests); RBI: nothing detectable |

Figures, written to `figures/` by the scripts and not included here (smiles, surface, ATM term structure, QQ plot, pricing error by moneyness, calibration fits, event paths). Detailed notes with every caveat: `docs/phase{2,3,4,5}_notes.md`.

### Things that did not work (and what the checks showed)
- VG is not a good return model here (Student-t beats it) and not better than Merton for options. One shared VG parameter set misses the term structure of skew (6-14 day skew 4.3 vs 3.4 market; 60+ day 1.3 vs 2.3): the model's skew decays like T^-0.61, the market's like T^-0.18 (`results/phase4_skew_decay.csv`).
- Shared Merton calibrations sit on a parameter bound on 21 days (VG on 10 of them), all in 3 May - 4 Jun 2024, the pre-election run-up. Wider bounds (1.7-3.3x), random multistarts and a global optimiser improved the fit by at most 0.025 vol pt; but on 24 of the 42 flagged-day fits the wide-box solution itself sits on a bound of the wide box, so even wider boxes are untested (`results/phase4_global_check.csv`).
- Butterfly-arbitrage freedom of the SVI smiles depends entirely on the moneyness range tested.
- The implied dividend yield is too noisy to use; only the forward is used.
- Earlier versions had a mis-specified Black-Scholes benchmark, a mis-scaled persistence benchmark and truncated Merton tails; these were found in review and fixed (history in the notes).

## Data (not included in this repository)
No datasets are committed. Inputs used, and how to obtain them (details in `data/README.md`):
- **NSE F&O end-of-day "UDiFF" bhavcopy**, NIFTY index options, 1 Mar - 30 Sep 2024 (142 trading days; public NSE archive): `py data/download_all.py`.
- **India VIX** and (optional) **NIFTY 50** from Yahoo Finance (`^INDIAVIX`, `^NSEI`): same script.
- **NIFTY 50 daily close 2007-2026** and the **2-year India G-sec yield** (Bloomberg `NIFTY Index` / `GTINR2Y Govt`, `PX_LAST`): licensed, supplied by the author, not redistributable. Put them in `data/raw/nifty_px_last.csv` and `data/raw/gsec2y_px_last.csv` (two columns: `date,value`), or provide the Bloomberg export folder as described in `data/README.md`.
The result tables and figures are not included either, because they are derived from the licensed Bloomberg series. The scripts write them to `results/` and `figures/` once the inputs are in place; files in those folders mentioned in this README and the notes are produced that way.

## Layout
```
data/            download_all.py, README.md (sources, licensing), raw/ (git-ignored where licensed)
src/             bs.py (Black-76, implied vol)  clean.py (filters, forward from parity)  svi.py  surface.py
                 return_models.py garch.py rolling.py (Phase 3)  pricing.py (VG gamma mixture, Merton series; COS only as cross-check)  calibrate.py (Phase 4)
scripts/         phase2.py phase2_vix_check.py phase3.py phase3_vg_checks.py phase4.py phase4_exact_iv_check.py
                 phase4_global_check.py phase4_pricer_check.py phase4_q_vs_p.py phase4_skew_decay.py phase4_price_buckets.py
                 phase5.py make_notebooks.py
notebooks/       one per phase; they display the saved results and figures (saved WITHOUT outputs: nbconvert is blocked on this machine; the code cells were run as plain Python and work)
tests/           47 tests (pricer vs closed forms / independent series, calibration round-trips, forward estimation, SVI, return models, event study)
docs/            phase notes and write-up
results/ figures/  outputs of the scripts
```

## Reproduce
```
pip install -r requirements.txt            # Python 3.14 was used
py data/download_all.py                    # public data; see data/README.md for the two licensed Bloomberg series
# Run everything from the repo root, in PowerShell (cmd.exe does not support the `;` below); bash users: export OPENBLAS_NUM_THREADS=1
$env:OPENBLAS_NUM_THREADS=1                # avoids memory exhaustion with process pools
py scripts/phase2.py                       # cleaning + SVI + arbitrage checks + sensitivity (several minutes, 12 processes)
py scripts/phase2_vix_check.py
py scripts/phase3.py ; py scripts/phase3_vg_checks.py
py scripts/phase4.py                       # calibration + evaluation (about 10 min, 14 processes)
py scripts/phase4_pricer_check.py          # VG pricer vs an independent Fourier integral
py scripts/phase4_exact_iv_check.py ; py scripts/phase4_global_check.py ; py scripts/phase4_q_vs_p.py ; py scripts/phase4_skew_decay.py ; py scripts/phase4_price_buckets.py
py scripts/phase5.py
py -m pytest tests -q                      # 1-6 minutes depending on the machine
py scripts/make_notebooks.py
```
All randomness is seeded. Expect the same numbers up to optimiser tolerance.

## Honest limitations
Closing prices only (no bid/ask); one seven-month sample; 2-year G-sec yield as the risk-free proxy (sensitivity untested); HAC t-statistics over days are a rough guide (autocorrelated days, calibrations reuse quotes);
18 all-days paired tests in Phase 4 (Holm-adjusted p-values in `results/phase4_paired.csv`; the calm-regime rows are an ex-post selection and are not part of that family); event study has one Budget and one election; no git history exists for the build, so "choices made before looking at results" is a statement, not proof.
