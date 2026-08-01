"""
FTEI × Econometrica — Main Replication Script (v1.0)
=====================================================
Paper: "Market Efficiency in the Frequency Domain:
       The Fourier Transform Entropy Index (FTEI)"
Author: Dr. Hongjun Gou
Institution: Institute of Quantitative Economics and Finance, Chongqing University
Date: 2026-07-19
Version: 1.0 (CherryClaw-executed, real data)
License: Open Financial Data License v1.0 — Academic Non-Commercial Use

Description
-----------
Computes the Fourier Transform Entropy Index (FTEI), a spectral-domain
measure of market efficiency grounded in information theory.
This v1.0 implementation loads real historical market data from
submission/data/raw/*.csv (downloaded via download_data.py).

Pipeline
--------
1. Load daily log-returns from Yahoo Finance CSV (GSPC, IXIC, DJI)
2. Load daily VIX from FRED (VIXCLS.csv)
3. Compute rolling-window FTEI (window=252, step=5)
4. Regress FTEI ~ Volatility + Liquidity + VIX (HAC standard errors)
5. Produce figures (per-index + comparison) and summary tables

Reproducibility
---------------
Data sources: Yahoo Finance (public), FRED (with API key, non-proprietary).
Sample period: 2000-01-03 → 2024-12-30 (~6,288 trading days).
No random number generation; results are deterministic given input data.
See MANIFEST.json in ../data/raw/ for MD5 checksums.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import fft
import statsmodels.api as sm

warnings.filterwarnings("ignore")
# No np.random.seed — this script uses ONLY real data.

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
OUTPUT_DIR = (HERE.parent / "results_v1").resolve()
FIG_DIR = OUTPUT_DIR / "figures"
TAB_DIR = OUTPUT_DIR / "tables"
LOG_DIR = OUTPUT_DIR / "logs"
for d in (FIG_DIR, TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 252      # 1 trading year
STEP_SIZE = 5             # weekly step
MIN_PERIODS = 126         # 6 months minimum

# Ticker → CSV filename mapping (matches download_data.py output)
TICKER_TO_CSV = {
    "S&P 500":          "GSPC.csv",
    "NASDAQ Composite": "IXIC.csv",
    "Dow Jones":        "DJI.csv",
}
INDICES = list(TICKER_TO_CSV.keys())

SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"


# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
def _now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


class Tee:
    """Redirect stdout to both console and log file."""
    def __init__(self, log_path: Path):
        self.file = open(log_path, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, s):
        self.stdout.write(s); self.file.write(s); self.file.flush()
    def flush(self):
        self.stdout.flush(); self.file.flush()
    def close(self):
        self.file.close()


# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────
def load_returns(symbol: str,
                 start: str = SAMPLE_START,
                 end: str = SAMPLE_END) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """
    Load daily log-returns for a market index from local CSV.

    Data provenance: Yahoo Finance, downloaded via download_data.py.
    Returns log(Close_t / Close_{t-1}) with NaN dropped.

    Returns
    -------
    log_returns : np.ndarray, shape (T,)
    dates       : pd.DatetimeIndex, shape (T,)
    """
    csv_name = TICKER_TO_CSV.get(symbol)
    if csv_name is None:
        raise KeyError(f"Unknown symbol: {symbol}. Known: {INDICES}")

    path = DATA_DIR / csv_name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python download_data.py --group core_equity"
        )

    # yfinance CSV has 3 header rows (Price/Ticker/Date); skip properly
    df = pd.read_csv(path, skiprows=[1, 2])
    # First column is the date
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()

    if "Close" not in df.columns:
        raise ValueError(
            f"'Close' column not found in {path}. Columns: {list(df.columns)}"
        )

    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    close = close.loc[start:end]
    if len(close) < 500:
        raise ValueError(f"Too few observations for {symbol}: {len(close)}")

    log_ret_series = np.log(close / close.shift(1)).dropna()
    return log_ret_series.values.astype(float), log_ret_series.index


def load_vix(start: str = SAMPLE_START,
             end: str = SAMPLE_END) -> pd.Series:
    """
    Load daily VIX (CBOE) from FRED-downloaded CSV.
    Forward-fills weekend/holiday gaps.
    """
    path = DATA_DIR / "VIXCLS.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run: python download_data.py --group fred")

    df = pd.read_csv(path)
    # FRED CSV: first col = Date (index_col=0 written by save_csv)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()

    vix = pd.to_numeric(df["VIXCLS"], errors="coerce")
    vix = vix.loc[start:end].ffill().dropna()
    return vix


# ─────────────────────────────────────────────────────────────
# CORE ALGORITHM (unchanged from original design)
# ─────────────────────────────────────────────────────────────
def compute_ftei(returns: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute FTEI for a single window.

    Steps:
    1. Standardize returns (zero mean, unit variance)
    2. Apply DFT via FFT
    3. Power spectral density: S(f_k) = |R(f_k)|^2
    4. Normalize: p(f_k) = S(f_k) / Σ S(f_j)
    5. Shannon entropy: H = -Σ p·log(p)
    6. Normalize to [0,1]: FTEI = H / log(len(p))

    Returns: (FTEI, H_raw, H_max)
    """
    n = len(returns)
    if n < 4:
        return np.nan, np.nan, np.nan

    r_std = (returns - np.mean(returns)) / (np.std(returns) + 1e-12)
    R = fft(r_std)
    S = np.abs(R[:n // 2]) ** 2
    S_total = np.sum(S)
    if S_total < 1e-12:
        return np.nan, np.nan, np.nan
    p = S / S_total
    H_raw = -np.sum(p * np.log(p + 1e-12))
    H_max = np.log(len(p))
    ftei = float(np.clip(H_raw / (H_max + 1e-12), 0.0, 1.0))
    return ftei, float(H_raw), float(H_max)


def compute_rolling_ftei(returns: np.ndarray,
                         dates: pd.DatetimeIndex,
                         window: int,
                         step: int) -> pd.DataFrame:
    """Compute rolling-window FTEI series with date alignment."""
    rows = []
    for start_idx in range(0, len(returns) - window + 1, step):
        seg = returns[start_idx:start_idx + window]
        ftei, H_raw, H_max = compute_ftei(seg)
        mid_idx = start_idx + window // 2
        rows.append({
            "start_idx": start_idx,
            "mid_idx":   mid_idx,
            "start_date": dates[start_idx],
            "mid_date":   dates[mid_idx],
            "end_date":   dates[start_idx + window - 1],
            "FTEI":  ftei,
            "H_raw": H_raw,
            "H_max": H_max,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# REGRESSION (real VIX, HAC standard errors)
# ─────────────────────────────────────────────────────────────
def run_ftei_regression(ftei_df: pd.DataFrame,
                        returns: np.ndarray,
                        dates: pd.DatetimeIndex,
                        vix_series: pd.Series) -> dict:
    """
    Estimate: FTEI_t = α + β1·Vol_t + β2·Liq_t + β3·VIX_t + ε_t

    - Vol_t : rolling std of returns (realized vol proxy)
    - Liq_t : rolling mean of |returns| (activity proxy)
    - VIX_t : real CBOE VIX at mid_date

    Uses HAC (Newey-West, lag=5) standard errors.
    """
    vol = pd.Series(returns).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(returns)).rolling(ROLLING_WINDOW).mean().values

    mid_idx = ftei_df["mid_idx"].values
    mid_dates = ftei_df["mid_date"].values

    y = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
    X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
    X_vix = np.array([vix_series.reindex([pd.Timestamp(d)]).ffill().iloc[0]
                      if pd.Timestamp(d) in vix_series.index
                      else vix_series.reindex([pd.Timestamp(d)], method="ffill").iloc[0]
                      for d in mid_dates], dtype=float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y = y[mask]
    X_vol = X_vol[mask]; X_liq = X_liq[mask]; X_vix = X_vix[mask]

    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    return {
        "alpha":      float(model.params[0]),
        "beta_vol":   float(model.params[1]),
        "beta_liq":   float(model.params[2]),
        "beta_vix":   float(model.params[3]),
        "se_alpha":   float(model.bse[0]),
        "se_vol":     float(model.bse[1]),
        "se_liq":     float(model.bse[2]),
        "se_vix":     float(model.bse[3]),
        "t_alpha":    float(model.tvalues[0]),
        "t_vol":      float(model.tvalues[1]),
        "t_liq":      float(model.tvalues[2]),
        "t_vix":      float(model.tvalues[3]),
        "p_alpha":    float(model.pvalues[0]),
        "p_vol":      float(model.pvalues[1]),
        "p_liq":      float(model.pvalues[2]),
        "p_vix":      float(model.pvalues[3]),
        "r_squared":  float(model.rsquared),
        "adj_r2":     float(model.rsquared_adj),
        "n_obs":      int(model.nobs),
        "summary":    model.summary().as_text(),
    }


# ─────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────
def plot_ftei(ftei_df: pd.DataFrame, title: str, output_path: Path):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(ftei_df["mid_date"], ftei_df["FTEI"],
            color="navy", linewidth=1.0, alpha=0.9)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.fill_between(ftei_df["mid_date"], ftei_df["FTEI"], 0.5,
                    where=ftei_df["FTEI"] >= 0.5, alpha=0.25,
                    color="green", label="Efficient regime")
    ax.fill_between(ftei_df["mid_date"], ftei_df["FTEI"], 0.5,
                    where=ftei_df["FTEI"] < 0.5, alpha=0.25,
                    color="red", label="Inefficient regime")
    # Annotate major crises
    for crisis_date, label in [("2008-09-15", "Lehman"),
                                ("2020-03-16", "COVID")]:
        ax.axvline(pd.Timestamp(crisis_date), color="black",
                   linewidth=0.6, linestyle=":", alpha=0.6)
        ax.text(pd.Timestamp(crisis_date), 0.03, label,
                fontsize=8, rotation=90, alpha=0.7)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("FTEI (Normalized)", fontsize=11)
    ax.set_title(f"Rolling FTEI — {title}", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {output_path.name}")


def plot_comparison(all_results: dict, output_path: Path):
    fig, ax = plt.subplots(figsize=(13, 5))
    colors = {"S&P 500": "navy", "NASDAQ Composite": "darkgreen", "Dow Jones": "darkorange"}
    for name, df in all_results.items():
        ax.plot(df["mid_date"], df["FTEI"],
                label=name, linewidth=1.0, alpha=0.85,
                color=colors.get(name, "gray"))
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    for crisis_date, label in [("2008-09-15", "Lehman"),
                                ("2020-03-16", "COVID"),
                                ("2001-09-11", "9/11")]:
        ax.axvline(pd.Timestamp(crisis_date), color="black",
                   linewidth=0.6, linestyle=":", alpha=0.5)
        ax.text(pd.Timestamp(crisis_date), 0.03, label,
                fontsize=8, rotation=90, alpha=0.7)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("FTEI (Normalized)", fontsize=11)
    ax.set_title("FTEI Dynamics Across Major U.S. Indices (2000–2024)",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {output_path.name}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    log_path = LOG_DIR / "run_v1.log"
    tee = Tee(log_path)
    sys.stdout = tee

    try:
        print("=" * 70)
        print(f"  FTEI Replication v1.0 — CherryClaw Execution")
        print(f"  Started at (UTC): {_now()}")
        print(f"  Data dir  : {DATA_DIR}")
        print(f"  Output dir: {OUTPUT_DIR}")
        print("=" * 70)

        vix = load_vix()
        print(f"\n[VIX] Loaded {len(vix)} obs, {vix.index.min().date()} → {vix.index.max().date()}")

        all_results, reg_results = {}, {}

        for symbol in INDICES:
            print(f"\n>>> Processing: {symbol}")
            returns, dates = load_returns(symbol)
            print(f"    Observations: {len(returns)}  "
                  f"({dates[0].date()} → {dates[-1].date()})")
            print(f"    Return stats: mean={np.mean(returns)*252:.4f}/yr, "
                  f"std={np.std(returns)*np.sqrt(252):.4f}/yr, "
                  f"min={np.min(returns):.4f}, max={np.max(returns):.4f}")

            ftei_df = compute_rolling_ftei(returns, dates, ROLLING_WINDOW, STEP_SIZE)
            ftei_df = ftei_df[ftei_df["FTEI"].notna()].reset_index(drop=True)
            all_results[symbol] = ftei_df
            print(f"    Rolling windows: {len(ftei_df)}")
            print(f"    FTEI — mean={ftei_df['FTEI'].mean():.4f}, "
                  f"std={ftei_df['FTEI'].std():.4f}, "
                  f"min={ftei_df['FTEI'].min():.4f}, "
                  f"max={ftei_df['FTEI'].max():.4f}")

            plot_ftei(ftei_df, symbol, FIG_DIR / f"ftei_{TICKER_TO_CSV[symbol].replace('.csv','')}.png")

            reg = run_ftei_regression(ftei_df, returns, dates, vix)
            reg_results[symbol] = reg
            print(f"    Regression (HAC lag=5, n={reg['n_obs']}):")
            print(f"      α         = {reg['alpha']:+.4f} (t={reg['t_alpha']:+.2f}, p={reg['p_alpha']:.4f})")
            print(f"      β_vol     = {reg['beta_vol']:+.4f} (t={reg['t_vol']:+.2f}, p={reg['p_vol']:.4f})")
            print(f"      β_liq     = {reg['beta_liq']:+.4f} (t={reg['t_liq']:+.2f}, p={reg['p_liq']:.4f})")
            print(f"      β_vix     = {reg['beta_vix']:+.4f} (t={reg['t_vix']:+.2f}, p={reg['p_vix']:.4f})")
            print(f"      R²={reg['r_squared']:.4f}, adj-R²={reg['adj_r2']:.4f}")

        # Cross-index comparison figure
        plot_comparison(all_results, FIG_DIR / "ftei_comparison.png")

        # Master CSV of all rolling FTEI series
        combined = pd.concat(
            [df.assign(Index=name) for name, df in all_results.items()],
            ignore_index=True)
        combined.to_csv(TAB_DIR / "ftei_rolling_all.csv", index=False)
        print(f"\n  [Saved] tables/ftei_rolling_all.csv ({len(combined)} rows)")

        # Regression summary table
        reg_summary = pd.DataFrame([
            {"Index": name,
             "n_obs": r["n_obs"],
             "alpha": r["alpha"], "p_alpha": r["p_alpha"],
             "beta_vol": r["beta_vol"], "p_vol": r["p_vol"],
             "beta_liq": r["beta_liq"], "p_liq": r["p_liq"],
             "beta_vix": r["beta_vix"], "p_vix": r["p_vix"],
             "R2": r["r_squared"], "adj_R2": r["adj_r2"]}
            for name, r in reg_results.items()
        ])
        reg_summary.to_csv(TAB_DIR / "regression_summary.csv", index=False)
        print(f"  [Saved] tables/regression_summary.csv")

        # Descriptive stats table
        desc = pd.DataFrame([
            {"Index": name,
             "n_windows": len(df),
             "start_date": df["mid_date"].min().strftime("%Y-%m-%d"),
             "end_date":   df["mid_date"].max().strftime("%Y-%m-%d"),
             "FTEI_mean": df["FTEI"].mean(),
             "FTEI_std":  df["FTEI"].std(),
             "FTEI_min":  df["FTEI"].min(),
             "FTEI_max":  df["FTEI"].max(),
             "FTEI_p05":  df["FTEI"].quantile(0.05),
             "FTEI_p95":  df["FTEI"].quantile(0.95)}
            for name, df in all_results.items()
        ])
        desc.to_csv(TAB_DIR / "descriptive_stats.csv", index=False)
        print(f"  [Saved] tables/descriptive_stats.csv")

        # Full regression summaries (text)
        for name, reg in reg_results.items():
            fn = f"regression_{TICKER_TO_CSV[name].replace('.csv','')}.txt"
            with open(TAB_DIR / fn, "w", encoding="utf-8") as f:
                f.write(reg["summary"])
        print(f"  [Saved] tables/regression_*.txt (3 files)")

        # Machine-readable results JSON (for cross-validation with v2.0)
        results_json = {
            "version": "1.0",
            "executed_by": "CherryClaw",
            "run_at_utc": _now(),
            "sample_start": SAMPLE_START,
            "sample_end": SAMPLE_END,
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE,
            "indices": {
                name: {
                    "n_returns": int(len(all_results[name])),
                    "ftei_mean": float(all_results[name]["FTEI"].mean()),
                    "ftei_std":  float(all_results[name]["FTEI"].std()),
                    "ftei_min":  float(all_results[name]["FTEI"].min()),
                    "ftei_max":  float(all_results[name]["FTEI"].max()),
                    "regression": {k: v for k, v in reg_results[name].items()
                                   if k != "summary"},
                }
                for name in INDICES
            }
        }
        with open(TAB_DIR / "results_summary.json", "w", encoding="utf-8") as f:
            json.dump(results_json, f, indent=2, ensure_ascii=False, default=str)
        print(f"  [Saved] tables/results_summary.json (canonical output for v2.0 cross-check)")

        print("\n" + "=" * 70)
        print(f"  v1.0 execution complete at (UTC): {_now()}")
        print(f"  All outputs → {OUTPUT_DIR}")
        print("=" * 70)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
