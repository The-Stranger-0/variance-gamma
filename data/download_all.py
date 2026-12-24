"""Fetch every PUBLIC input of the project into data/raw/ (run from the repo root:  py data/download_all.py).

  1. NSE F&O bhavcopy (NIFTY index options), 2024-03-01..2024-09-30      -> data/raw/nifty_options.csv.gz   (src/download_bhavcopy.py; ~140 trading days, a few minutes)
  2. India VIX from Yahoo Finance (^INDIAVIX)                             -> data/raw/indiavix_yf.csv        (cross-check in Phase 2 / 5 only)
  3. NIFTY 50 close from Yahoo Finance (^NSEI)                            -> data/raw/nifty_yf.csv           (a FREE alternative to the Bloomberg series, see data/README.md)

NOT downloadable here: the Bloomberg NIFTY close (2007-2026) and the 2-year G-sec yield used for Phases 2-3. See data/README.md."""
import sys; sys.path.insert(0, ".")
from pathlib import Path
import yfinance as yf
from src import download_bhavcopy

RAW = Path("data/raw"); RAW.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    if not (RAW / "nifty_options.csv.gz").exists():
        download_bhavcopy.main("2024-03-01", "2024-09-30")
    for sym, name, a, b in (("^INDIAVIX", "indiavix_yf.csv", "2024-03-01", "2024-10-01"), ("^NSEI", "nifty_yf.csv", "2007-01-01", "2026-06-01")):
        d = yf.download(sym, start=a, end=b, progress=False, auto_adjust=False)
        if d.empty: raise SystemExit(f"no data returned for {sym}")
        d.to_csv(RAW / name); print(sym, len(d), "rows ->", RAW / name)
