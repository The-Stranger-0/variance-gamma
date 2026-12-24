"""Writes notebooks/phase1..5 .ipynb. Each notebook READS the saved results and figures of the matching script (it does not recompute the slow parts) and explains what each table means.
To regenerate numbers, run the scripts in the order given in README.md; then `py scripts/make_notebooks.py` and, optionally, execute the notebooks with nbconvert."""
import nbformat as nbf
from pathlib import Path

H = "import sys; sys.path.insert(0, '..'); import pandas as pd, numpy as np; from IPython.display import Image, display; pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)"


def nb(name, cells):
    n = nbf.v4.new_notebook(); n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    Path("notebooks").mkdir(exist_ok=True); nbf.write(n, f"notebooks/{name}.ipynb")


nb("phase1_data", [
    ("md", "# Phase 1: data\nNSE end-of-day option 'bhavcopy' for NIFTY index options, 1 Mar - 30 Sep 2024. Each row is one (date, expiry, strike, call/put) with a **closing price** (`ClsPric`), volume and open interest. There is no bid/ask, so prices can be stale for illiquid strikes.\nDownload with `py data/download_all.py`; cleaning is in `src/clean.py`."),
    ("code", H + "\nraw = pd.read_csv('../data/raw/nifty_options.csv.gz'); print(raw.shape); raw.head()"),
    ("md", "## Cleaning funnel\nEach step removes quotes that cannot support a trustworthy implied vol (too close to expiry, no volume, price below 1 INR, put-call-parity outliers, deep wings, and quotes that break static no-arbitrage across strikes). Thresholds are judgement calls; Phase 2's sensitivity table shows the results barely move when they change."),
    ("code", "pd.read_csv('../results/phase2_filter_report.csv')"),
    ("md", "## What put-call parity says about the data\nFor a European option pair, call - put = discounted (F - K). We use it to *infer the forward F* per expiry (the median of K + (C-P)/df across strikes), which absorbs interest and dividends. Quotes whose parity residual is large (> 0.2% of F) are dropped as stale. The implied dividend yield that comes out is noisy (about -15% to +9.5%), so we never use it directly; only F matters."),
])
nb("phase2_iv_surface_svi", [
    ("md", "# Phase 2: clean IV surface with SVI\nImplied vol (IV) = the Black-76 volatility that reproduces a market price. SVI ('stochastic volatility inspired') is a 5-parameter curve for *total variance* w(k) = sigma^2 T across log-moneyness k = ln(K/F). We fit one per (day, expiry) with a mild no-arbitrage penalty.\nRead `docs/phase2_notes.md` for every caveat. Key ones: 32% of slices have a parameter on a bound (parameters are weakly identified; the *curve* is the result), butterfly arbitrage depends strongly on the k-range tested."),
    ("code", H + "\nsv = pd.read_csv('../results/phase2_svi_params.csv'); print(len(sv), 'slices kept;', sv.date.nunique(), 'days'); sv.head()"),
    ("code", "display(Image('../figures/p2_smiles.png')); display(Image('../figures/p2_atm_term.png')); display(Image('../figures/p2_surface3d.png'))"),
    ("md", "## Sensitivity: does the headline depend on my filter and penalty choices?\nEvery row changes one choice. The median 30-day ATM IV is 12.7-12.9% throughout."),
    ("code", "pd.read_csv('../results/phase2_sensitivity.csv')"),
    ("md", "## Cross-check against India VIX\nOur 30-day constant-maturity ATM IV vs the exchange's India VIX: correlation 0.955 in levels, 0.936 in daily changes; ours is about 0.9 vol points lower (different construction: VIX uses a model-free variance-swap style formula)."),
    ("code", "print(open('../results/phase2_log.txt').read()[-3500:])"),
])
nb("phase3_return_models", [
    ("md", "# Phase 3: do Variance Gamma returns beat simpler models?\nModels for daily NIFTY log returns: GBM (normal), Student-t, GARCH(1,1)-t, Merton jump-diffusion, Variance Gamma. Fit by maximum likelihood on 2007-2019, scored on 2020-2026 (log-likelihood, AIC/BIC, VaR coverage, Newey-West paired tests).\n**Result in one line:** VG beats a normal but loses to a plain Student-t, is not reliably different from Merton, and GARCH-t beats everything. See `docs/phase3_notes.md`."),
    ("code", H + "\npd.read_csv('../results/phase3_table_primary.csv', index_col=0)"),
    ("code", "pd.read_csv('../results/phase3_robustness_primary.csv')"),
    ("code", "pd.read_csv('../results/phase3_coverage_primary.csv')"),
    ("code", "display(Image('../figures/p3_qq.png')); print(open('../results/phase3_vg_checks.txt').read())"),
])
nb("phase4_option_pricing", [
    ("md", "# Phase 4: does Variance Gamma price NIFTY options better than Black-Scholes?\nEach day we calibrate BS (flat / per expiry), VG and Merton (shared across expiries, and per expiry) to that day's cleaned option prices, then price the SAME day (in-sample) and the NEXT day's quotes of the same expiries with the parameters fixed (out-of-sample). Error = implied-vol RMSE in vol points. A persistence benchmark (yesterday's SVI smile) is included.\nBlack-Scholes is fitted by minimising the exact IV error (mean market IV); VG/Merton minimise vega-weighted price error (first-order equal), checked in `scripts/phase4_exact_iv_check.py`."),
    ("code", H + "\npd.read_csv('../results/phase4_metrics.csv').round(3)"),
    ("md", "## Calm-regime numbers (REGIME SELECTION, not robustness)\nThe 21 days where a shared model's calibration hit a parameter bound are all 3 May - 4 Jun 2024 (the pre-election run-up). Removing them removes the hardest days for VG/Merton, so this table is 'calm regime only'."),
    ("code", "pd.read_csv('../results/phase4_metrics_calm_regime.csv').round(3)"),
    ("code", "pd.read_csv('../results/phase4_skew.csv').query(\"tag=='ins'\").round(2)"),
    ("code", "pr = pd.read_csv('../results/phase4_paired.csv'); pr[~pr.tag.str.contains('window')].round(3)"),
    ("code", "display(Image('../figures/p4_error_by_moneyness.png')); display(Image('../figures/p4_fit_2024-07-15.png')); display(Image('../figures/p4_fit_2024-06-04.png')); display(Image('../figures/p4_daily_rmse.png'))"),
    ("code", "pd.read_csv('../results/phase4_global_check.csv').drop(columns=['local_params','wide_params','de_wide_params'], errors='ignore').round(3).head(40)"),
])
nb("phase5_event_study", [
    ("md", "# Phase 5 (extension): ATM IV and skew around scheduled events\nEvent-day change in 30-day ATM IV vs the distribution of changes on non-event days (global and local to the event). RBI policy (3), Union Budget (1), election result (1). Descriptive only: one event cannot establish a pattern. See `docs/phase5_notes.md`."),
    ("code", H + "\npd.read_csv('../results/phase5_events.csv').round(3)"),
    ("code", "pd.read_csv('../results/phase5_groups.csv').round(4)"),
    ("code", "display(Image('../figures/p5_events_timeline.png')); display(Image('../figures/p5_event_paths.png'))"),
])
print("notebooks written")
