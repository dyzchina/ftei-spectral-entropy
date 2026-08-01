"""
FTEI x Econometrica -- CBOE Placebo Data Download (Sprint 6 W3)
================================================================
Paper:  "A Spectral-Entropy Diagnostic of Volatility in the Frequency
         Domain: Asymptotic Theory and Evidence from Equity Markets"
Author: Dr. Hongjun Gou (ICBC / Chongqing University)
Version: 2026-07-27  (companion to download_data.py)

Purpose
-------
Persist the CBOE cross-asset placebo family (OVX / GVZ / EVZ) into
submission/data/raw/, closing the last data-provenance gap identified
in the Sprint 6 W3 audit. These three series are the empirical
backbone of the Referee-Response Module C (Section 5.3 -- CBOE
cross-asset placebo showing VIX beta approx 3x OVX beta and EVZ null
on NASDAQ).

Coverage
--------
1. OVXCLS -- CBOE Crude Oil ETF Volatility Index      (FRED, 2007+)
2. GVZCLS -- CBOE Gold ETF Volatility Index           (FRED, 2008+)
3. EVZCLS -- CBOE EuroCurrency ETF Volatility Index   (FRED, 2007+)

Outputs (../data/raw/)
----------------------
- OVXCLS.csv / GVZCLS.csv / EVZCLS.csv    per-series close price
- MANIFEST_placebo.json                   run metadata (companion to
                                          MANIFEST.json; does not
                                          modify the main manifest)

Usage
-----
    cd submission/scripts
    # FRED_API_KEY must be present in .env (same file used by
    # download_data.py)
    python download_placebo_data.py
    python download_placebo_data.py --start 2007-01-01 --end 2024-12-31

Independence Statement
----------------------
This script is a stand-alone extension of download_data.py. It does
NOT modify download_data.py or the main MANIFEST.json. The CBOE
placebo series are stored alongside the 22 main-paper datasets under
a companion MANIFEST_placebo.json, keeping the main provenance chain
unchanged while adding the referee-response layer.

Notes on VSTOXX (why not Yahoo)
-------------------------------
The original design used Yahoo ticker "^V2TX" (VSTOXX). That ticker
was withdrawn from Yahoo Finance in 2024. stooq now serves a JS-based
anti-bot page that blocks automated scraping. The referee-response
therefore switched to the CBOE cross-asset placebo family, which is
served by FRED under the OVXCLS / GVZCLS / EVZCLS symbols with the
same daily-close semantics as VIXCLS.

License: Open Financial Data License v1.0 -- Academic Non-Commercial Use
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


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Reuse the .env used by download_data.py
load_dotenv(HERE / ".env")
FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()

DEFAULT_START = "2000-01-01"   # FRED will start each series from
                               # its true first available date; we
                               # request a wide window and let FRED
                               # truncate.
DEFAULT_END = "2024-12-31"

# --- CBOE placebo family (FRED symbols) ---
PLACEBO_SERIES: List[Tuple[str, str, str]] = [
    # (series_id, group_label, human-readable description)
    ("OVXCLS", "cboe_placebo", "CBOE Crude Oil ETF Volatility Index"),
    ("GVZCLS", "cboe_placebo", "CBOE Gold ETF Volatility Index"),
    ("EVZCLS", "cboe_placebo", "CBOE EuroCurrency ETF Volatility Index"),
]


# ---------------------------------------------------------------------------
# Helpers  (mirroring download_data.py so md5 semantics are identical)
# ---------------------------------------------------------------------------
def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
# FRED download  (fredapi -- same library used by download_data.py)
# ---------------------------------------------------------------------------
def download_fred(series_id: str, start: str, end: str) -> pd.DataFrame:
    if not FRED_API_KEY:
        raise RuntimeError(
            "FRED_API_KEY is empty. Put it in submission/scripts/.env "
            "(the same file used by download_data.py)."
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
            # Drop NaN days (FRED returns NaN for weekends/holidays)
            s = s.dropna()
            df = s.to_frame(name=series_id)
            df.index.name = "Date"
            return df
        except Exception as e:
            print(f"    [retry {attempt+1}/3] {series_id}: {e}", file=sys.stderr)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download FRED {series_id} after 3 attempts")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Download CBOE placebo family (OVX/GVZ/EVZ) for FTEI paper"
    )
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end",   default=DEFAULT_END)
    args = parser.parse_args()

    manifest: Dict = {
        "run_at": datetime.utcnow().isoformat() + "Z",
        "start": args.start,
        "end":   args.end,
        "group": "cboe_placebo",
        "companion_to": "MANIFEST.json",
        "purpose": ("CBOE cross-asset volatility placebo family "
                    "supporting Section 5.3 (Referee-Response Module C). "
                    "Replaces the delisted Yahoo VSTOXX (^V2TX)."),
        "items": [],
        "errors": [],
    }

    print("=" * 70)
    print(f"  FTEI CBOE-Placebo Download   -  range: {args.start} -> {args.end}")
    print(f"  Output: {DATA_DIR}")
    print(f"  FRED key: {'loaded' if FRED_API_KEY else 'MISSING (check .env)'}")
    print("=" * 70)

    for series_id, subgroup, desc in PLACEBO_SERIES:
        try:
            print(f"\n  Downloading {series_id} ({desc})...")
            df = download_fred(series_id, args.start, args.end)
            path = DATA_DIR / f"{series_id}.csv"
            meta = save_csv(df, path)
            meta.update({
                "source": "fred",
                "series_id": series_id,
                "subgroup": subgroup,
                "description": desc,
            })
            manifest["items"].append(meta)
            print(f"    OK  {series_id:10s} {meta['rows']:>6d} rows  "
                  f"{meta['first_date']} -> {meta['last_date']}  "
                  f"md5={meta['md5'][:8]}...")
        except Exception as e:
            print(f"    FAIL {series_id}: {e}")
            manifest["errors"].append({"series_id": series_id, "error": str(e)})

    # Write companion manifest
    manifest_path = DATA_DIR / "MANIFEST_placebo.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    n_ok = len(manifest["items"])
    n_err = len(manifest["errors"])
    print("\n" + "=" * 70)
    print(f"  Done. {n_ok} placebo series saved,  {n_err} errors.")
    print(f"  Companion manifest -> {manifest_path}")
    print("=" * 70)

    if n_err:
        sys.exit(1)


if __name__ == "__main__":
    main()
