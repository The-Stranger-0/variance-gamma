"""Download NSE end-of-day F&O bhavcopy files (new UDiFF format) for a date window.

Only NIFTY index options rows are kept, to keep the repo small. Raw zips are
NOT committed; run this script to rebuild data/raw/nifty_options.csv.gz.

Usage: py src/download_bhavcopy.py 2024-03-01 2024-09-30   (or run data/download_all.py)
"""
import io, sys, time, zipfile
from pathlib import Path
import pandas as pd
import requests

URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d}_F_0000.csv.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
EXPECTED_DAYS = 142      # trading days in 2024-03-01..2024-09-30 that the project data contains
KEEP = ["TradDt", "XpryDt", "StrkPric", "OptnTp", "OpnPric", "HghPric", "LwPric", "ClsPric",
        "LastPric", "PrvsClsgPric", "UndrlygPric", "SttlmPric", "OpnIntrst", "TtlTradgVol", "TtlTrfVal"]


def fetch_day(day: pd.Timestamp, session: requests.Session):
    r = session.get(URL.format(d=day.strftime("%Y%m%d")), timeout=30)
    if r.status_code == 404 or (r.status_code == 200 and len(r.content) < 1000):
        return None  # not published: exchange holiday (network errors are NOT swallowed here, they raise)
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content), compression="zip")
    df = df[(df.TckrSymb == "NIFTY") & (df.FinInstrmTp == "IDO")]
    return df[KEEP]


def main(start: str, end: str):
    OUT.mkdir(parents=True, exist_ok=True)
    s = requests.Session(); s.headers["User-Agent"] = "Mozilla/5.0"
    frames, skipped, failed = [], [], []
    for day in pd.bdate_range(start, end):
        for attempt in range(3):
            try:
                df = fetch_day(day, s); break
            except requests.RequestException:
                time.sleep(2)
        else:
            failed.append(day.date()); continue
        (frames if df is not None else skipped).append(df if df is not None else day.date())
        time.sleep(0.2)
    if failed:                                            # never write a partial dataset (checked first so the failed dates are reported)
        raise SystemExit(f"NETWORK FAILURES on {failed}; nothing written. Re-run.")
    if (start, end) == ("2024-03-01", "2024-09-30") and len(frames) != EXPECTED_DAYS:       # a missing archive file looks like a holiday (404), so check the known day count
        raise SystemExit(f"expected {EXPECTED_DAYS} trading days for the default window, got {len(frames)}; skipped: {skipped}. Nothing written.")
    print(f"{len(frames)} trading days; {len(skipped)} weekdays skipped (holidays/not published; NSE's special Saturday sessions are not covered): {skipped}")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / "nifty_options.csv.gz", index=False); print(f"{len(out):,} rows -> {OUT / 'nifty_options.csv.gz'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
