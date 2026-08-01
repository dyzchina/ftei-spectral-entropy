"""
FTEI × Econometrica — Main Replication Script (canonical, v1.2 series)
======================================================================
Paper:   "A Spectral-Entropy Diagnostic of Volatility in the Frequency
          Domain: Asymptotic Theory and Evidence from Equity Markets"
Authors: Hongjun Gou (ICBC Beijing) + Yongjun Hua (Chongqing University)
Target:  Econometrica
Version: 1.2 (FTEI-family, real data, output path = results/)
License: Open Financial Data License v1.0 — Academic Non-Commercial Use

Reproducibility note (2026-07-29)
---------------------------------
This is the *authoritative* main-empirical script whose output feeds
`paper/section5_empirical.tex` (Table 1: `regression_family.tex`).
The earlier `ftei_main.py` is the v1.0 spurious baseline (standardized
returns → FTEI≈1 for every window; β_vix null) and is *not* part of the
canonical pipeline; it is retained for reference only.

FTEI-family (this script)
-------------------------
Spec        Input          Role in paper
FTEI-M      log|r_t|       Main (canonical panel headline)
FTEI-R1     |r_t|          Robustness check 1
FTEI-R2     r_t^2          Robustness check 2 (realized variance)

Canonical hypothesis
--------------------
H1  β_vix < 0  (VIX ↑ → cross-frequency volatility burst → FTEI ↓)
H2  β_vol < 0  (realized vol ↑ → FTEI ↓)
H3  |β_liq|    smaller (liquidity as control)

Data range      : 2000-01-03 → 2024-12-30 (6,285 trading days)
Standard errors : HAC (Newey-West, lag = 5).
"""

from __future__ import annotations

import io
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
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# Force UTF-8 stdout on Windows consoles that default to GBK/cp936; needed
# because the log lines print math glyphs (β, ², →). Reviewers running the
# script on a Chinese-Windows terminal without this line hit UnicodeEncodeError.
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)
if hasattr(sys.stderr, "buffer"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
OUT_ROOT = (HERE.parent / "results_v2").resolve()
MAIN_DIR = OUT_ROOT / "main"
ROB_DIR = OUT_ROOT / "robustness"
LOG_DIR = OUT_ROOT / "logs"
for d in (MAIN_DIR / "figures", MAIN_DIR / "tables",
          ROB_DIR / "figures", ROB_DIR / "tables", LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"
EPS = 1e-8

TICKER_TO_CSV = {
    "S&P 500":          "GSPC.csv",
    "NASDAQ Composite": "IXIC.csv",
    "Dow Jones":        "DJI.csv",
}
INDICES = list(TICKER_TO_CSV.keys())

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, s): self.stdout.write(s); self.f.write(s); self.f.flush()
    def flush(self):    self.stdout.flush(); self.f.flush()
    def close(self):    self.f.close()


def _utcnow(): return datetime.utcnow().isoformat(timespec="seconds") + "Z"


# ─────────────────────────────────────────────────────────────
# DATA LOADERS
# ─────────────────────────────────────────────────────────────
def load_returns(symbol: str) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """Load daily log-returns for a market index from Yahoo CSV."""
    path = DATA_DIR / TICKER_TO_CSV[symbol]
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run download_data.py")
    df = pd.read_csv(path, skiprows=[1, 2])
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    close = close.loc[SAMPLE_START:SAMPLE_END]
    if len(close) < 500:
        raise ValueError(f"{symbol}: only {len(close)} observations")
    ser = np.log(close / close.shift(1)).dropna()
    return ser.values.astype(float), ser.index


def load_vix() -> pd.Series:
    path = DATA_DIR / "VIXCLS.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    vix = pd.to_numeric(df["VIXCLS"], errors="coerce")
    return vix.loc[SAMPLE_START:SAMPLE_END].ffill().dropna()


# ─────────────────────────────────────────────────────────────
# FTEI KERNELS
# ─────────────────────────────────────────────────────────────
def _shannon(p: np.ndarray) -> float:
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x: np.ndarray) -> Tuple[float, float, float]:
    """
    Core spectral FTEI on preprocessed input x (already scale-appropriate).
    Steps: demean → FFT → PSD → normalize → Shannon → /log(N)
    Returns (FTEI, H_raw, H_max)
    """
    n = len(x)
    if n < 4: return np.nan, np.nan, np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan, np.nan, np.nan
    p = S / tot
    H = _shannon(p)
    Hmax = np.log(len(p))
    return float(np.clip(H / (Hmax + 1e-12), 0.0, 1.0)), float(H), float(Hmax)


def ftei_M(r: np.ndarray) -> Tuple[float, float, float]:
    """FTEI-M (Main, canonical): log|r| — log-volatility spectrum."""
    return _spectral_ftei(np.log(np.abs(r) + EPS))


def ftei_R1(r: np.ndarray) -> Tuple[float, float, float]:
    """FTEI-R1 (Robustness 1): |r| — absolute return spectrum."""
    return _spectral_ftei(np.abs(r))


def ftei_R2(r: np.ndarray) -> Tuple[float, float, float]:
    """FTEI-R2 (Robustness 2): r^2 — realized variance spectrum."""
    return _spectral_ftei(r * r)


SPECS: dict[str, Tuple[Callable, str]] = {
    "FTEI-M":  (ftei_M,  "log|r_t| (log-volatility)"),
    "FTEI-R1": (ftei_R1, "|r_t|"),
    "FTEI-R2": (ftei_R2, "r_t^2 (realized variance)"),
}


# ─────────────────────────────────────────────────────────────
# ROLLING & REGRESSION
# ─────────────────────────────────────────────────────────────
def rolling_ftei(returns: np.ndarray,
                 dates: pd.DatetimeIndex,
                 kernel: Callable) -> pd.DataFrame:
    rows = []
    for s in range(0, len(returns) - ROLLING_WINDOW + 1, STEP_SIZE):
        seg = returns[s:s + ROLLING_WINDOW]
        ftei, H, Hmax = kernel(seg)
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "start_idx":  s,
            "mid_idx":    mid,
            "start_date": dates[s],
            "mid_date":   dates[mid],
            "end_date":   dates[s + ROLLING_WINDOW - 1],
            "FTEI":       ftei,
            "H_raw":      H,
            "H_max":      Hmax,
        })
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


def regression(ftei_df: pd.DataFrame,
               returns: np.ndarray,
               dates: pd.DatetimeIndex,
               vix: pd.Series) -> dict:
    vol = pd.Series(returns).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(returns)).rolling(ROLLING_WINDOW).mean().values
    mid_idx = ftei_df["mid_idx"].values
    mid_dates = pd.DatetimeIndex(ftei_df["mid_date"].values)

    y = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
    X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
    X_vix = vix.reindex(mid_dates, method="ffill").values.astype(float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y = y[mask]; X_vol = X_vol[mask]; X_liq = X_liq[mask]; X_vix = X_vix[mask]

    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    return {
        "n_obs": int(m.nobs),
        "alpha":  float(m.params[0]),  "se_alpha": float(m.bse[0]),
        "t_alpha":float(m.tvalues[0]), "p_alpha":  float(m.pvalues[0]),
        "beta_vol": float(m.params[1]), "se_vol": float(m.bse[1]),
        "t_vol":  float(m.tvalues[1]),  "p_vol":  float(m.pvalues[1]),
        "beta_liq": float(m.params[2]), "se_liq": float(m.bse[2]),
        "t_liq":  float(m.tvalues[2]),  "p_liq":  float(m.pvalues[2]),
        "beta_vix": float(m.params[3]), "se_vix": float(m.bse[3]),
        "t_vix":  float(m.tvalues[3]),  "p_vix":  float(m.pvalues[3]),
        "r2":     float(m.rsquared),    "adj_r2": float(m.rsquared_adj),
        "summary": m.summary().as_text(),
    }


def stars(p: float) -> str:
    if p < 0.01:  return "***"
    if p < 0.05:  return "**"
    if p < 0.10:  return "*"
    return ""


# ─────────────────────────────────────────────────────────────
# LATEX TABLE GENERATOR
# ─────────────────────────────────────────────────────────────
def latex_regression_table(all_reg: dict, out_path: Path):
    """Produce Econometrica-style regression table (β with SE below in parens)."""
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{FTEI-family regressions: $\text{FTEI}_t = \alpha + \beta_{\text{vol}}\text{RV}_t + \beta_{\text{liq}}\text{Liq}_t + \beta_{\text{vix}}\text{VIX}_t + \varepsilon_t$}")
    lines.append(r"\label{tab:ftei_family}")
    lines.append(r"\begin{tabular}{lccc|ccc|ccc}")
    lines.append(r"\hline\hline")
    lines.append(r"           & \multicolumn{3}{c|}{FTEI-M ($\log|r|$)} & \multicolumn{3}{c|}{FTEI-R1 ($|r|$)} & \multicolumn{3}{c}{FTEI-R2 ($r^2$)} \\")
    lines.append(r"           & S\&P & NASDAQ & Dow  & S\&P & NASDAQ & Dow  & S\&P & NASDAQ & Dow \\")
    lines.append(r"\hline")

    def _row(label, key_beta, key_se, key_p):
        cells = []
        for spec in ("FTEI-M", "FTEI-R1", "FTEI-R2"):
            for idx in INDICES:
                r = all_reg[(spec, idx)]
                cells.append(f"{r[key_beta]:.4f}{stars(r[key_p])}")
        return f"{label} & " + " & ".join(cells) + r" \\"

    def _se_row(key_se):
        cells = []
        for spec in ("FTEI-M", "FTEI-R1", "FTEI-R2"):
            for idx in INDICES:
                r = all_reg[(spec, idx)]
                cells.append(f"({r[key_se]:.4f})")
        return " & " + " & ".join(cells) + r" \\"

    lines.append(_row(r"$\alpha$",       "alpha",    "se_alpha", "p_alpha"))
    lines.append(_se_row("se_alpha"))
    lines.append(_row(r"$\beta_{\text{vol}}$", "beta_vol", "se_vol", "p_vol"))
    lines.append(_se_row("se_vol"))
    lines.append(_row(r"$\beta_{\text{liq}}$", "beta_liq", "se_liq", "p_liq"))
    lines.append(_se_row("se_liq"))
    lines.append(_row(r"$\beta_{\text{vix}}$", "beta_vix", "se_vix", "p_vix"))
    lines.append(_se_row("se_vix"))
    lines.append(r"\hline")

    r2_cells = []
    for spec in ("FTEI-M", "FTEI-R1", "FTEI-R2"):
        for idx in INDICES:
            r2_cells.append(f"{all_reg[(spec, idx)]['r2']:.3f}")
    lines.append(r"$R^2$ & " + " & ".join(r2_cells) + r" \\")

    n_cells = [str(all_reg[(spec, idx)]["n_obs"])
               for spec in ("FTEI-M", "FTEI-R1", "FTEI-R2") for idx in INDICES]
    lines.append(r"$N$ & " + " & ".join(n_cells) + r" \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{tablenotes}\small")
    lines.append(r"\item HAC standard errors (Newey-West, 5 lags) in parentheses. $^*p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{table}")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────
CRISES = [
    ("2001-09-11", "9/11"),
    ("2008-09-15", "Lehman"),
    ("2011-08-05", "US downgrade"),
    ("2015-08-24", "China devaluation"),
    ("2020-03-16", "COVID"),
    ("2022-02-24", "Russia-Ukraine"),
]


def plot_main_series(series_by_index: dict, spec_label: str, out_path: Path):
    """Multi-panel: 3 indices stacked, showing FTEI dynamics with crisis lines."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    colors = {"S&P 500": "navy", "NASDAQ Composite": "darkgreen", "Dow Jones": "darkorange"}
    for ax, symbol in zip(axes, INDICES):
        df = series_by_index[symbol]
        ax.plot(df["mid_date"], df["FTEI"],
                linewidth=0.9, color=colors[symbol], alpha=0.9)
        # Mark crises
        for date_str, label in CRISES:
            ax.axvline(pd.Timestamp(date_str), color="red",
                       linewidth=0.5, linestyle=":", alpha=0.6)
        ax.set_title(f"{symbol}", fontsize=10)
        ax.set_ylabel("FTEI")
        ax.grid(True, alpha=0.3)
    # Annotate crises on top panel
    ymin, ymax = axes[0].get_ylim()
    for date_str, label in CRISES:
        axes[0].text(pd.Timestamp(date_str), ymax * 0.98, label,
                     fontsize=7, rotation=90, va="top", alpha=0.7)
    axes[-1].set_xlabel("Date")
    fig.suptitle(f"{spec_label}: Rolling FTEI, 2000–2024", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_family_comparison(all_series: dict, out_path: Path):
    """3 panels (one per spec), showing all 3 indices on same panel."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    colors = {"S&P 500": "navy", "NASDAQ Composite": "darkgreen", "Dow Jones": "darkorange"}
    for ax, spec in zip(axes, SPECS):
        for symbol in INDICES:
            df = all_series[(spec, symbol)]
            ax.plot(df["mid_date"], df["FTEI"],
                    label=symbol, linewidth=0.9, alpha=0.85,
                    color=colors[symbol])
        for date_str, label in CRISES:
            ax.axvline(pd.Timestamp(date_str), color="red",
                       linewidth=0.5, linestyle=":", alpha=0.5)
        ax.set_title(f"{spec}", fontsize=10, fontweight="bold")
        ax.set_ylabel("FTEI")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.suptitle("FTEI Family: Cross-Specification Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_beta_vix_bar(all_reg: dict, out_path: Path):
    """Coefficient plot: β_vix ± 1.96·SE for each (spec, index)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    x_labels, betas, ses = [], [], []
    colors_list = []
    palette = {"FTEI-M": "navy", "FTEI-R1": "darkgreen", "FTEI-R2": "darkorange"}
    for spec in SPECS:
        for idx in INDICES:
            r = all_reg[(spec, idx)]
            x_labels.append(f"{spec}\n{idx.split()[0]}")
            betas.append(r["beta_vix"])
            ses.append(r["se_vix"])
            colors_list.append(palette[spec])
    positions = np.arange(len(x_labels))
    betas = np.array(betas); ses = np.array(ses)
    ax.bar(positions, betas, yerr=1.96 * ses, capsize=4,
           color=colors_list, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(x_labels, rotation=0, fontsize=8)
    ax.set_ylabel(r"$\beta_{\mathrm{vix}}$")
    ax.set_title(r"FTEI-family: $\beta_{\mathrm{vix}}$ estimates with 95% CI (HAC lag=5)",
                 fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    log_path = LOG_DIR / "run_v1_2.log"
    tee = Tee(log_path); sys.stdout = tee

    try:
        print("=" * 74)
        print(f"  FTEI v1.2 (Family: M / R1 / R2) — CherryClaw Execution")
        print(f"  Start (UTC): {_utcnow()}")
        print(f"  Sample: {SAMPLE_START} → {SAMPLE_END}, window={ROLLING_WINDOW}, step={STEP_SIZE}")
        print("=" * 74)

        vix = load_vix()
        print(f"\n[VIX] {len(vix)} obs, {vix.index.min().date()} → {vix.index.max().date()}")

        all_series = {}   # (spec, index) → ftei_df
        all_reg    = {}   # (spec, index) → regression dict

        for symbol in INDICES:
            r, dates = load_returns(symbol)
            ann_ret = np.mean(r) * 252 * 100
            ann_vol = np.std(r) * np.sqrt(252) * 100
            print(f"\n>>> {symbol}: {len(r)} obs ({dates[0].date()} → {dates[-1].date()})  "
                  f"ann_ret={ann_ret:.2f}%, ann_vol={ann_vol:.2f}%")

            for spec, (kernel, desc) in SPECS.items():
                df = rolling_ftei(r, dates, kernel)
                all_series[(spec, symbol)] = df

                reg = regression(df, r, dates, vix)
                all_reg[(spec, symbol)] = reg

                print(f"  {spec:8s} [{desc:32s}]  "
                      f"FTEI mean={df['FTEI'].mean():.4f} std={df['FTEI'].std():.4f}  "
                      f"β_vix={reg['beta_vix']:+.5f}{stars(reg['p_vix']):3s} "
                      f"(t={reg['t_vix']:+.2f})  R²={reg['r2']:.3f}")

        # ── SAVE per-index CSV per spec ────────────────────────────────
        print("\n" + "-" * 74)
        for spec in SPECS:
            target_dir = MAIN_DIR if spec == "FTEI-M" else ROB_DIR
            combined = pd.concat(
                [all_series[(spec, idx)].assign(Index=idx) for idx in INDICES],
                ignore_index=True)
            fp = target_dir / "tables" / f"{spec.lower().replace('-', '_')}_rolling.csv"
            combined.to_csv(fp, index=False)
            print(f"  [Saved] {fp.relative_to(OUT_ROOT)} ({len(combined)} rows)")

        # ── SAVE regression summary CSV ────────────────────────────────
        reg_rows = []
        for (spec, idx), r in all_reg.items():
            reg_rows.append({
                "spec": spec, "index": idx, "n_obs": r["n_obs"],
                "alpha": r["alpha"], "se_alpha": r["se_alpha"],
                "beta_vol": r["beta_vol"], "se_vol": r["se_vol"], "p_vol": r["p_vol"],
                "beta_liq": r["beta_liq"], "se_liq": r["se_liq"], "p_liq": r["p_liq"],
                "beta_vix": r["beta_vix"], "se_vix": r["se_vix"], "t_vix": r["t_vix"], "p_vix": r["p_vix"],
                "r2": r["r2"], "adj_r2": r["adj_r2"],
            })
        reg_df = pd.DataFrame(reg_rows)
        reg_df.to_csv(MAIN_DIR / "tables" / "regression_family.csv", index=False)
        reg_df.to_csv(ROB_DIR / "tables" / "regression_family.csv", index=False)
        print(f"  [Saved] main/tables/regression_family.csv  (canonical)")

        # ── LATEX TABLE ────────────────────────────────────────────────
        latex_path = MAIN_DIR / "tables" / "regression_family.tex"
        latex_regression_table(all_reg, latex_path)
        print(f"  [Saved] main/tables/regression_family.tex  (Econometrica-ready)")

        # ── FIGURES: main spec (FTEI-M) — 3 indices stacked ────────────
        m_series = {idx: all_series[("FTEI-M", idx)] for idx in INDICES}
        plot_main_series(m_series, "FTEI-M (log|r_t|)", MAIN_DIR / "figures" / "ftei_M_main.png")
        print(f"  [Saved] main/figures/ftei_M_main.png")

        for spec in ("FTEI-R1", "FTEI-R2"):
            s_map = {idx: all_series[(spec, idx)] for idx in INDICES}
            plot_main_series(s_map, f"{spec}", ROB_DIR / "figures" / f"{spec.lower().replace('-','_')}_main.png")
            print(f"  [Saved] robustness/figures/{spec.lower().replace('-','_')}_main.png")

        # ── FIGURES: family comparison (all 3 specs) ───────────────────
        plot_family_comparison(all_series, MAIN_DIR / "figures" / "ftei_family_comparison.png")
        print(f"  [Saved] main/figures/ftei_family_comparison.png")

        # ── FIGURES: β_vix coefficient plot ────────────────────────────
        plot_beta_vix_bar(all_reg, MAIN_DIR / "figures" / "beta_vix_family.png")
        print(f"  [Saved] main/figures/beta_vix_family.png")

        # ── DESCRIPTIVE TABLE ──────────────────────────────────────────
        desc_rows = []
        for (spec, idx), df in all_series.items():
            desc_rows.append({
                "spec": spec, "index": idx,
                "n_windows": len(df),
                "FTEI_mean": df["FTEI"].mean(),
                "FTEI_std":  df["FTEI"].std(),
                "FTEI_min":  df["FTEI"].min(),
                "FTEI_max":  df["FTEI"].max(),
                "FTEI_p05":  df["FTEI"].quantile(0.05),
                "FTEI_p95":  df["FTEI"].quantile(0.95),
                "range":     df["FTEI"].max() - df["FTEI"].min(),
            })
        pd.DataFrame(desc_rows).to_csv(MAIN_DIR / "tables" / "descriptive_family.csv", index=False)
        print(f"  [Saved] main/tables/descriptive_family.csv")

        # ── STATSMODELS FULL TEXT SUMMARIES ────────────────────────────
        for (spec, idx), r in all_reg.items():
            target = MAIN_DIR if spec == "FTEI-M" else ROB_DIR
            fname = f"regression_{spec.lower().replace('-','_')}_{TICKER_TO_CSV[idx].replace('.csv','')}.txt"
            (target / "tables" / fname).write_text(r["summary"], encoding="utf-8")

        # ── MACHINE-READABLE CANONICAL OUTPUT ──────────────────────────
        canonical = {
            "version": "1.2",
            "family": "FTEI-M / FTEI-R1 / FTEI-R2",
            "executed_by": "CherryClaw",
            "run_at_utc": _utcnow(),
            "sample_start": SAMPLE_START,
            "sample_end": SAMPLE_END,
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE,
            "hac_lags": HAC_LAGS,
            "specs": {spec: SPECS[spec][1] for spec in SPECS},
            "indices": INDICES,
            "results": {
                f"{spec}||{idx}": {
                    "ftei_stats": {
                        "n_windows": int(len(all_series[(spec, idx)])),
                        "ftei_mean": float(all_series[(spec, idx)]["FTEI"].mean()),
                        "ftei_std":  float(all_series[(spec, idx)]["FTEI"].std()),
                        "ftei_min":  float(all_series[(spec, idx)]["FTEI"].min()),
                        "ftei_max":  float(all_series[(spec, idx)]["FTEI"].max()),
                    },
                    "regression": {k: v for k, v in all_reg[(spec, idx)].items()
                                   if k != "summary"},
                }
                for spec in SPECS for idx in INDICES
            }
        }
        with open(MAIN_DIR / "tables" / "canonical_results.json", "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, default=str)
        print(f"  [Saved] main/tables/canonical_results.json  ← v3.0 cross-check anchor")

        # ── ECONOMETRICA HYPOTHESIS TESTS SUMMARY ──────────────────────
        print("\n" + "=" * 74)
        print("  HYPOTHESIS TESTS")
        print("=" * 74)
        for spec in SPECS:
            print(f"\n[{spec}]")
            all_neg = True; all_sig = True
            for idx in INDICES:
                r = all_reg[(spec, idx)]
                sig = r["p_vix"] < 0.05
                neg = r["beta_vix"] < 0
                mark = "✓" if (sig and neg) else "✗"
                print(f"  {mark} {idx:20s} β_vix={r['beta_vix']:+.5f} "
                      f"(t={r['t_vix']:+.2f}, p={r['p_vix']:.4f})")
                if not neg: all_neg = False
                if not sig: all_sig = False
            verdict = ("✅ H1 CONFIRMED"
                       if (all_neg and all_sig) else "⚠️ H1 partial")
            print(f"  {verdict} across all 3 indices")

        print("\n" + "=" * 74)
        print(f"  v1.2 execution complete at (UTC): {_utcnow()}")
        print(f"  Output root: {OUT_ROOT}")
        print("=" * 74)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
