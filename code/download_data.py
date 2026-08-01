"""
FTEI × Econometrica — Data Download Pipeline
============================================
Paper: "Market Efficiency in the Frequency Domain:
       The Fourier Transform Entropy Index (FTEI)"
Author: Dr. Hongjun Gou (Chongqing University)
Version: 2026-07-19

This script downloads ALL data required for the FTEI paper from
public, free sources (Yahoo Finance + FRED). No proprietary access.

Coverage
--------
1. Core U.S. equity indices  : S&P 500, NASDAQ, Dow Jones
2. Volatility & sentiment   : VIX (FRED VIXCLS)
3. Macro / rates (FRED)     : DGS10, DGS2, T10Y2Y, BAA, AAA, DFF, CPIAUCSL, UNRATE
4. Cross-asset (Yahoo)      : Gold, Oil, USD-Index, TLT
5. Cross-country indices    : DAX, FTSE, CAC, Nikkei, HSI, SSE

Outputs (../data/raw/)
----------------------
- <ticker>.csv            per-ticker OHLCV or FRED series
- MANIFEST.json           run metadata (source, ranges, checksums)

Usage
-----
    cd submission/scripts
    pip install -r requirements.txt
    python download_data.py                # download all
    python download_data.py --group core   # only core equities+VIX
    python download_data.py --start 2000-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load .env from this scripts folder
load_dotenv(HERE / ".env")
FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()

DEFAULT_START = "2000-01-01"
DEFAULT_END = "2024-12-31"

# --- Yahoo Finance tickers ---
YAHOO_GROUPS: Dict[str, List[Tuple[str, str]]] = {
    "core_equity": [
        ("^GSPC", "S&P 500"),
        ("^IXIC", "NASDAQ Composite"),
        ("^DJI", "Dow Jones Industrial"),
    ],
    "cross_asset": [
        ("GC=F", "Gold Futures"),
        ("CL=F", "WTI Crude Oil Futures"),
        ("DX-Y.NYB", "US Dollar Index"),
        ("TLT", "iShares 20+ Year Treasury ETF"),
    ],
    "cross_country": [
        ("^GDAXI", "DAX (Germany)"),
        ("^FTSE", "FTSE 100 (UK)"),
        ("^FCHI", "CAC 40 (France)"),
        ("^N225", "Nikkei 225 (Japan)"),
        ("^HSI", "Hang Seng (HK)"),
        ("000001.SS", "SSE Composite (China)"),
    ],
}

# --- FRED series ---
FRED_SERIES: List[Tuple[str, str, str]] = [
    # (series_id, group, description)
    ("VIXCLS",    "sentiment", "CBOE VIX (daily close)"),
    ("DGS10",     "rates",     "10-Year Treasury Constant Maturity"),
    ("DGS2",      "rates",     "2-Year Treasury Constant Maturity"),
    ("T10Y2Y",    "rates",     "Term spread 10Y - 2Y"),
    ("BAA",       "credit",    "Moody's Baa corporate bond yield"),
    ("AAA",       "credit",    "Moody's Aaa corporate bond yield"),
    ("DFF",       "policy",    "Federal Funds Effective Rate (daily)"),
    ("CPIAUCSL",  "macro",     "CPI-U All Items SA"),
    ("UNRATE",    "macro",     "Unemployment Rate"),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_filename(ticker: str) -> str:
    return ticker.replace("^", "").replace("=", "_").replace(".", "_")


def save_csv(df: pd.DataFrame, path: Path) -> Dict:
    df.to_csv(path)
    return {
        "path": str(path.name),
        "rows": len(df),
        "first_date": str(df.index.min().date()) if len(df) else None,
        "last_date":  str(df.index.max().date()) if len(df) else None,
        "columns": list(df.columns),
        "md5": md5sum(path),
        "bytes": path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Yahoo download
# ---------------------------------------------------------------------------
def download_yahoo(ticker: str, name: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf
    for attempt in range(3):
        try:
            df = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if df is not None and len(df):
                # Flatten multi-level columns if any
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] for c in df.columns]
                df.index.name = "Date"
                return df
        except Exception as e:
            print(f"    [retry {attempt+1}/3] {ticker}: {e}", file=sys.stderr)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {ticker} after 3 attempts")


# ---------------------------------------------------------------------------
# FRED download
# ---------------------------------------------------------------------------
def download_fred(series_id: str, start: str, end: str) -> pd.DataFrame:
    if not FRED_API_KEY:
        raise RuntimeError(
            "FRED_API_KEY is empty. Put it in submission/scripts/.env"
        )
    from fredapi import Fred
    fred = Fred(api_key=FRED_API_KEY)
    for attempt in range(3):
        try:
            s = fred.get_series(
                series_id,
                observation_start=start,
                observation_end=end,
            )
            df = s.to_frame(name=series_id)
            df.index.name = "Date"
            return df
        except Exception as e:
            print(f"    [retry {attempt+1}/3] {series_id}: {e}", file=sys.stderr)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download FRED {series_id} after 3 attempts")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def download_group(
    group: str,
    start: str,
    end: str,
    manifest: Dict,
    only: List[str] | None = None,
) -> None:
    print(f"\n=== Group: {group} ===")

    # Yahoo groups
    if group in YAHOO_GROUPS:
        for ticker, name in tqdm(YAHOO_GROUPS[group], desc=f"Yahoo/{group}"):
            if only and ticker not in only:
                continue
            try:
                df = download_yahoo(ticker, name, start, end)
                fname = f"{safe_filename(ticker)}.csv"
                path = DATA_DIR / fname
                meta = save_csv(df, path)
                meta.update({"source": "yahoo", "ticker": ticker, "name": name})
                manifest["items"].append(meta)
                tqdm.write(f"    ✓ {ticker:12s} {meta['rows']:>6d} rows  {meta['first_date']} → {meta['last_date']}")
            except Exception as e:
                tqdm.write(f"    ✗ {ticker}: {e}")
                manifest["errors"].append({"ticker": ticker, "error": str(e)})

    # FRED (single group tag "fred" collapses all series)
    elif group == "fred":
        for series_id, subgroup, desc in tqdm(FRED_SERIES, desc="FRED"):
            if only and series_id not in only:
                continue
            try:
                df = download_fred(series_id, start, end)
                path = DATA_DIR / f"{series_id}.csv"
                meta = save_csv(df, path)
                meta.update({
                    "source": "fred",
                    "series_id": series_id,
                    "subgroup": subgroup,
                    "description": desc,
                })
                manifest["items"].append(meta)
                tqdm.write(f"    ✓ {series_id:10s} [{subgroup:9s}] {meta['rows']:>6d} rows")
            except Exception as e:
                tqdm.write(f"    ✗ {series_id}: {e}")
                manifest["errors"].append({"series_id": series_id, "error": str(e)})


def main():
    parser = argparse.ArgumentParser(description="Download all data for FTEI paper")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end",   default=DEFAULT_END)
    parser.add_argument(
        "--group",
        choices=["all", "core", "core_equity", "cross_asset", "cross_country", "fred"],
        default="all",
        help="Which group to download. 'core' = core_equity + fred(VIX only)."
    )
    args = parser.parse_args()

    manifest: Dict = {
        "run_at": datetime.utcnow().isoformat() + "Z",
        "start": args.start,
        "end":   args.end,
        "group": args.group,
        "items": [],
        "errors": [],
    }

    print("=" * 70)
    print(f"  FTEI Data Download   —  range: {args.start} → {args.end}")
    print(f"  Output: {DATA_DIR}")
    print(f"  FRED key: {'✅ loaded' if FRED_API_KEY else '❌ MISSING (check .env)'}")
    print("=" * 70)

    if args.group == "all":
        for g in ("core_equity", "cross_asset", "cross_country", "fred"):
            download_group(g, args.start, args.end, manifest)
    elif args.group == "core":
        download_group("core_equity", args.start, args.end, manifest)
        download_group("fred", args.start, args.end, manifest, only=["VIXCLS"])
    else:
        download_group(args.group, args.start, args.end, manifest)

    # Write manifest
    manifest_path = DATA_DIR / "MANIFEST.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    n_ok = len(manifest["items"])
    n_err = len(manifest["errors"])
    print("\n" + "=" * 70)
    print(f"  Done. {n_ok} datasets saved,  {n_err} errors.")
    print(f"  Manifest → {manifest_path}")
    print("=" * 70)

    if n_err:
        sys.exit(1)


if __name__ == "__main__":
    main()
