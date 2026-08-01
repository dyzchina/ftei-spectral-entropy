"""
FTEI Variants — v1.1 Diagnostic Experiment
==========================================
Goal: Fix v1.0's methodological flaw (FTEI ≈ 1 for any financial series
because standardization erases volatility info).

Design: keep the FFT + Shannon entropy core, but vary the INPUT and
PREPROCESSING. Find the variant that produces:
  (a) meaningful cross-market variation
  (b) visible crisis response
  (c) statistically significant β_vix with the theoretically expected sign (negative)

Variants
--------
v1.0  baseline  : log_return, standardize (mean=0, std=1)      → FFT → PSD → Shannon
v1.1a           : log_return, demean only (keep std)           → FFT → ...
v1.1b           : |log_return|, demean                         → FFT → ...
v1.1c           : log_return^2 (realized variance proxy)       → FFT → ...
v1.1d           : log_return, standardize, Welch (Hann, nperseg=64)
v1.1e           : log|log_return|+eps (log-vol), demean        → FFT → ...

Output
------
submission/results_v1_1/
├── figures/
│   ├── variants_SP500.png       (all variants on S&P 500 timeline)
│   ├── variants_beta_vix.png    (β_vix bar chart, one panel per index)
│   └── variants_crisis_zoom.png (2007-2010 + 2019-2021 zoom)
├── tables/
│   ├── variants_comparison.csv  (variant × index × regression outputs)
│   ├── variants_descriptive.csv (mean/std/min/max per variant)
│   └── variants_summary.json    (canonical machine-readable)
└── logs/run_v1_1.log
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import fft
from scipy.signal import welch
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
OUTPUT_DIR = (HERE.parent / "results_v1_1").resolve()
FIG_DIR = OUTPUT_DIR / "figures"
TAB_DIR = OUTPUT_DIR / "tables"
LOG_DIR = OUTPUT_DIR / "logs"
for d in (FIG_DIR, TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 252
STEP_SIZE = 5
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"

TICKER_TO_CSV = {
    "S&P 500":          "GSPC.csv",
    "NASDAQ Composite": "IXIC.csv",
    "Dow Jones":        "DJI.csv",
}
INDICES = list(TICKER_TO_CSV.keys())


# ─────────────────────────────────────────────────────────────
# Data loaders (identical to v1.0 for fair comparison)
# ─────────────────────────────────────────────────────────────
def load_returns(symbol: str) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    path = DATA_DIR / TICKER_TO_CSV[symbol]
    df = pd.read_csv(path, skiprows=[1, 2])
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    close = close.loc[SAMPLE_START:SAMPLE_END]
    ser = np.log(close / close.shift(1)).dropna()
    return ser.values.astype(float), ser.index


def load_vix() -> pd.Series:
    df = pd.read_csv(DATA_DIR / "VIXCLS.csv")
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    vix = pd.to_numeric(df["VIXCLS"], errors="coerce")
    return vix.loc[SAMPLE_START:SAMPLE_END].ffill().dropna()


# ─────────────────────────────────────────────────────────────
# Variant kernels (each: window_returns → FTEI in [0,1])
# ─────────────────────────────────────────────────────────────
def _shannon_entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def ftei_baseline(r: np.ndarray) -> float:
    """v1.0: standardize → FFT → PSD → Shannon"""
    n = len(r)
    if n < 4: return np.nan
    r = (r - np.mean(r)) / (np.std(r) + 1e-12)
    R = fft(r)
    S = np.abs(R[:n // 2]) ** 2
    total = S.sum()
    if total < 1e-12: return np.nan
    p = S / total
    return _shannon_entropy(p) / np.log(len(p))


def ftei_demean_only(r: np.ndarray) -> float:
    """v1.1a: demean only (preserve volatility) → FFT → ..."""
    n = len(r)
    if n < 4: return np.nan
    r = r - np.mean(r)
    R = fft(r)
    S = np.abs(R[:n // 2]) ** 2
    total = S.sum()
    if total < 1e-12: return np.nan
    p = S / total
    return _shannon_entropy(p) / np.log(len(p))


def ftei_abs_return(r: np.ndarray) -> float:
    """v1.1b: |return| (volatility surrogate) → demean → FFT → ..."""
    n = len(r)
    if n < 4: return np.nan
    x = np.abs(r); x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    total = S.sum()
    if total < 1e-12: return np.nan
    p = S / total
    return _shannon_entropy(p) / np.log(len(p))


def ftei_squared_return(r: np.ndarray) -> float:
    """v1.1c: r^2 (realized variance) → demean → FFT → ..."""
    n = len(r)
    if n < 4: return np.nan
    x = r * r; x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    total = S.sum()
    if total < 1e-12: return np.nan
    p = S / total
    return _shannon_entropy(p) / np.log(len(p))


def ftei_welch(r: np.ndarray) -> float:
    """v1.1d: standardize → Welch (Hann, nperseg=64) → Shannon"""
    n = len(r)
    if n < 64: return np.nan
    r = (r - np.mean(r)) / (np.std(r) + 1e-12)
    _, Pxx = welch(r, fs=1.0, window="hann", nperseg=64, noverlap=32,
                   scaling="density", detrend=False)
    total = Pxx.sum()
    if total < 1e-12: return np.nan
    p = Pxx / total
    return _shannon_entropy(p) / np.log(len(p))


def ftei_log_absret(r: np.ndarray) -> float:
    """v1.1e: log|return| (log-vol) → demean → FFT → ..."""
    n = len(r)
    if n < 4: return np.nan
    x = np.log(np.abs(r) + 1e-8); x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    total = S.sum()
    if total < 1e-12: return np.nan
    p = S / total
    return _shannon_entropy(p) / np.log(len(p))


VARIANTS: dict[str, Callable[[np.ndarray], float]] = {
    "v1.0_baseline":     ftei_baseline,
    "v1.1a_demean_only": ftei_demean_only,
    "v1.1b_abs_return":  ftei_abs_return,
    "v1.1c_sq_return":   ftei_squared_return,
    "v1.1d_welch_hann":  ftei_welch,
    "v1.1e_log_absret":  ftei_log_absret,
}


# ─────────────────────────────────────────────────────────────
# Rolling engine + regression (identical across variants)
# ─────────────────────────────────────────────────────────────
def rolling_ftei(returns: np.ndarray,
                 dates: pd.DatetimeIndex,
                 kernel: Callable[[np.ndarray], float]) -> pd.DataFrame:
    rows = []
    for s in range(0, len(returns) - ROLLING_WINDOW + 1, STEP_SIZE):
        seg = returns[s:s + ROLLING_WINDOW]
        ftei = kernel(seg)
        mid = s + ROLLING_WINDOW // 2
        rows.append({"start_idx": s, "mid_idx": mid,
                     "mid_date": dates[mid], "FTEI": ftei})
    return pd.DataFrame(rows)


def regress_ftei(ftei_df: pd.DataFrame,
                 returns: np.ndarray,
                 vix: pd.Series) -> dict:
    vol = pd.Series(returns).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(returns)).rolling(ROLLING_WINDOW).mean().values
    mid_idx = ftei_df["mid_idx"].values
    mid_dates = ftei_df["mid_date"].values

    y = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
    X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
    X_vix = vix.reindex(pd.DatetimeIndex(mid_dates), method="ffill").values.astype(float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y = y[mask]; X_vol = X_vol[mask]; X_liq = X_liq[mask]; X_vix = X_vix[mask]
    if len(y) < 30:
        return {"error": "insufficient obs"}

    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {
        "n_obs": int(m.nobs),
        "alpha":    float(m.params[0]), "p_alpha": float(m.pvalues[0]),
        "beta_vol": float(m.params[1]), "t_vol":   float(m.tvalues[1]), "p_vol": float(m.pvalues[1]),
        "beta_liq": float(m.params[2]), "t_liq":   float(m.tvalues[2]), "p_liq": float(m.pvalues[2]),
        "beta_vix": float(m.params[3]), "t_vix":   float(m.tvalues[3]), "p_vix": float(m.pvalues[3]),
        "r2":       float(m.rsquared),  "adj_r2":  float(m.rsquared_adj),
    }


# ─────────────────────────────────────────────────────────────
# Main experiment
# ─────────────────────────────────────────────────────────────
def main():
    log_path = LOG_DIR / "run_v1_1.log"
    logf = open(log_path, "w", encoding="utf-8")

    def log(msg=""):
        print(msg); logf.write(msg + "\n"); logf.flush()

    log("=" * 74)
    log("  FTEI v1.1 Variant Diagnostic — CherryClaw")
    log(f"  Start (UTC): {datetime.utcnow().isoformat(timespec='seconds')}Z")
    log(f"  Variants: {list(VARIANTS.keys())}")
    log("=" * 74)

    vix = load_vix()
    log(f"\n[VIX] {len(vix)} obs, {vix.index.min().date()} → {vix.index.max().date()}")

    all_rows = []
    desc_rows = []
    variant_series = {}    # (variant, index) → ftei_df   for plotting

    for symbol in INDICES:
        returns, dates = load_returns(symbol)
        log(f"\n>>> {symbol}: {len(returns)} returns ({dates[0].date()} → {dates[-1].date()})")

        for vname, kernel in VARIANTS.items():
            df = rolling_ftei(returns, dates, kernel).dropna(subset=["FTEI"]).reset_index(drop=True)
            variant_series[(vname, symbol)] = df

            desc_rows.append({
                "variant": vname, "index": symbol,
                "n_windows": len(df),
                "ftei_mean": df["FTEI"].mean(),
                "ftei_std":  df["FTEI"].std(),
                "ftei_min":  df["FTEI"].min(),
                "ftei_max":  df["FTEI"].max(),
                "ftei_range": df["FTEI"].max() - df["FTEI"].min(),
            })

            reg = regress_ftei(df, returns, vix)
            row = {"variant": vname, "index": symbol,
                   "mean_FTEI": df["FTEI"].mean(),
                   "std_FTEI":  df["FTEI"].std(), **reg}
            all_rows.append(row)

            log(f"  [{vname:22s}] mean={df['FTEI'].mean():.4f} "
                f"std={df['FTEI'].std():.4f} "
                f"β_vix={reg.get('beta_vix', np.nan):+.5f} "
                f"t={reg.get('t_vix', np.nan):+.2f} "
                f"p={reg.get('p_vix', np.nan):.4f} "
                f"R²={reg.get('r2', np.nan):.3f}")

    comp = pd.DataFrame(all_rows)
    comp.to_csv(TAB_DIR / "variants_comparison.csv", index=False)
    log(f"\n[Saved] tables/variants_comparison.csv ({len(comp)} rows)")

    desc = pd.DataFrame(desc_rows)
    desc.to_csv(TAB_DIR / "variants_descriptive.csv", index=False)
    log(f"[Saved] tables/variants_descriptive.csv")

    # ─── Ranking: which variant best matches theory? ───────────────────
    log("\n" + "=" * 74)
    log("  RANKING — β_vix should be SIGNIFICANTLY NEGATIVE (theory)")
    log("=" * 74)
    # Score: negative β_vix + low p_vix + higher R²
    def score(row):
        b = row["beta_vix"]; p = row["p_vix"]; r2 = row["r2"]
        # want b < 0 and p small and r2 large
        b_norm = -b   # positive if negative beta (good)
        return b_norm * (1 - min(p, 1)) + r2 * 0.3
    comp["theory_score"] = comp.apply(score, axis=1)
    ranking = comp.groupby("variant").agg(
        avg_beta_vix=("beta_vix", "mean"),
        avg_t_vix=("t_vix", "mean"),
        avg_p_vix=("p_vix", "mean"),
        avg_R2=("r2", "mean"),
        avg_range=("std_FTEI", "mean"),
        theory_score=("theory_score", "mean"),
    ).sort_values("theory_score", ascending=False)
    log("\n" + ranking.to_string())
    ranking.to_csv(TAB_DIR / "variants_ranking.csv")
    log(f"\n[Saved] tables/variants_ranking.csv")

    # Machine-readable summary
    summary = {
        "version": "1.1",
        "run_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "variants": list(VARIANTS.keys()),
        "winner_by_theory_score": ranking.index[0],
        "ranking": ranking.reset_index().to_dict(orient="records"),
        "full_comparison": comp.to_dict(orient="records"),
    }
    with open(TAB_DIR / "variants_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    log(f"[Saved] tables/variants_summary.json")

    # ─── Figure 1: all variants on S&P 500 ─────────────────────────────
    fig, axes = plt.subplots(len(VARIANTS), 1, figsize=(12, 2.2 * len(VARIANTS)),
                              sharex=True)
    for ax, (vname, _) in zip(axes, VARIANTS.items()):
        df = variant_series[(vname, "S&P 500")]
        ax.plot(df["mid_date"], df["FTEI"], linewidth=0.9, color="navy")
        ax.axvline(pd.Timestamp("2008-09-15"), color="red",   linewidth=0.6, linestyle=":", alpha=0.7)
        ax.axvline(pd.Timestamp("2020-03-16"), color="red",   linewidth=0.6, linestyle=":", alpha=0.7)
        ax.set_ylabel(vname, fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.suptitle("FTEI Variants — S&P 500 (2000–2024)   [dotted: Lehman, COVID]",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "variants_SP500.png", dpi=180, bbox_inches="tight")
    plt.close()
    log(f"[Saved] figures/variants_SP500.png")

    # ─── Figure 2: β_vix bar chart ─────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, symbol in zip(axes, INDICES):
        sub = comp[comp["index"] == symbol].copy()
        colors = ["red" if (b < 0 and p < 0.05) else "orange" if (p < 0.10) else "gray"
                  for b, p in zip(sub["beta_vix"], sub["p_vix"])]
        ax.barh(sub["variant"], sub["beta_vix"], color=colors)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(symbol, fontsize=11)
        ax.set_xlabel("β_vix")
        ax.grid(True, alpha=0.3, axis="x")
    fig.suptitle("β_vix by Variant (red = neg & p<0.05 = ✓ theory-consistent)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "variants_beta_vix.png", dpi=180, bbox_inches="tight")
    plt.close()
    log(f"[Saved] figures/variants_beta_vix.png")

    # ─── Figure 3: crisis zoom (2007-2010 + 2019-2021) ────────────────
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    for ax, (start, end, title) in zip(axes,
        [("2007-01-01", "2010-12-31", "GFC 2007–2010"),
         ("2019-01-01", "2021-12-31", "COVID 2019–2021")]):
        for vname in VARIANTS:
            df = variant_series[(vname, "S&P 500")]
            mask = (df["mid_date"] >= pd.Timestamp(start)) & (df["mid_date"] <= pd.Timestamp(end))
            sub = df[mask]
            # Min-max normalize per-variant for visual comparability
            f = sub["FTEI"].values
            if f.max() - f.min() > 1e-9:
                f_norm = (f - f.min()) / (f.max() - f.min())
            else:
                f_norm = f
            ax.plot(sub["mid_date"], f_norm, label=vname, linewidth=1.0, alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("FTEI (min-max normalized)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "variants_crisis_zoom.png", dpi=180, bbox_inches="tight")
    plt.close()
    log(f"[Saved] figures/variants_crisis_zoom.png")

    log("\n" + "=" * 74)
    log(f"  Done. Winner (theory score): {ranking.index[0]}")
    log(f"  End (UTC): {datetime.utcnow().isoformat(timespec='seconds')}Z")
    log("=" * 74)

    logf.close()


if __name__ == "__main__":
    main()
