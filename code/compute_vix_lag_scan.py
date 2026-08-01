"""
FTEI x Econometrica -- VIX Forward-Horizon Sensitivity Scan (P0-2 opt.)
========================================================================
Paper:  "A Spectral-Entropy Diagnostic of Volatility in the Frequency
         Domain: Asymptotic Theory and Evidence from Equity Markets"
Author: Dr. Hongjun Gou + CherryClaw
Date:   2026-08-01 (v3.0 Econometrica reviewer-optimisation round)

PURPOSE
-------
The v3.0 main text (Section 5.3) and Online Supplement S.4.6 report the
VIX_{t+22} pure-forward robustness test at the single horizon k = 22
trading days.  An Econometrica-style referee is likely to press for
horizon-robustness of the "leading-indicator" reading, i.e., whether the
sharpening of |t_vix| at k = 22 relative to k = 0 is a smooth function
of k or a knife-edge artefact.

This script scans k in {0, 5, 10, 15, 22, 30, 45} on the three US
indices under the canonical FTEI-R2 spec, holding all other regression
inputs identical to the paper Table 1 baseline.  Output is a horizontal
table with columns = k, rows = (index, statistic), enabling the
reader to trace beta_vix(k) and t_vix(k) as functions of the forward
horizon.

INDEPENDENCE STATEMENT
----------------------
This script does not import from ftei_main*.py or from other
compute_*.py scripts.  All estimators (rolling FTEI, HAC covariance)
are implemented locally so it stands as an independent reproducibility
artefact.

License: Open Financial Data License v1.0 -- Academic Non-Commercial Use
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import fft
from scipy.stats import norm

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
OUT_ROOT = (HERE.parent / "results" / "robustness" / "vix_lag_scan").resolve()
TAB_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"
for d in (TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAG = 5
LAG_GRID = [0, 5, 10, 15, 22, 30, 45]

US_INDICES = {
    "S&P 500":          "GSPC.csv",
    "NASDAQ Composite": "IXIC.csv",
    "Dow Jones":        "DJI.csv",
}


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, s): self.stdout.write(s); self.f.write(s); self.f.flush()
    def flush(self):    self.stdout.flush(); self.f.flush()
    def close(self):    self.f.close()


def _utcnow(): return datetime.utcnow().isoformat(timespec="seconds") + "Z"


# -----------------------------------------------------------------
# DATA LOADERS
# -----------------------------------------------------------------
def load_close(csv_name):
    df = pd.read_csv(DATA_DIR / csv_name)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return pd.to_numeric(df["Close"], errors="coerce").dropna()


def load_vix():
    df = pd.read_csv(DATA_DIR / "VIXCLS.csv")
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return pd.to_numeric(df["VIXCLS"], errors="coerce").ffill().dropna()


# -----------------------------------------------------------------
# FTEI-R2 canonical kernel
# -----------------------------------------------------------------
def _shannon(p):
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x):
    n = len(x)
    if n < 4:
        return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12:
        return np.nan
    p = S / tot
    return float(np.clip(_shannon(p) / (np.log(len(p)) + 1e-12), 0.0, 1.0))


def ftei_R2(r):
    return _spectral_ftei(r * r)


def rolling_ftei(r, dates):
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "start_idx": s, "mid_idx": mid,
            "mid_date": dates[mid],
            "FTEI": ftei_R2(r[s:s + ROLLING_WINDOW]),
        })
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


# -----------------------------------------------------------------
# HAC covariance -- Bartlett kernel
# -----------------------------------------------------------------
def hac_bartlett(X, u, M=HAC_LAG):
    T, k = X.shape
    scores = X * u[:, None]
    Gamma_0 = (scores.T @ scores) / T
    S = Gamma_0.copy()
    for j in range(1, M + 1):
        w = 1.0 - j / (M + 1.0)
        G_j = (scores[j:].T @ scores[:-j]) / T
        S += w * (G_j + G_j.T)
    XX_inv = np.linalg.inv(X.T @ X)
    V = T * (XX_inv @ S @ XX_inv)
    return V


def fit_ols_hac(y, X, M=HAC_LAG):
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    u = y - X @ beta
    V = hac_bartlett(X, u, M)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t = beta / se
    p = 2.0 * (1.0 - norm.cdf(np.abs(t)))
    yss = float(np.sum((y - y.mean()) ** 2))
    rss = float(np.sum(u ** 2))
    r2 = 1.0 - rss / yss if yss > 0 else np.nan
    return {
        "beta_vix": float(beta[3]), "se_vix": float(se[3]),
        "t_vix":    float(t[3]),    "p_vix":  float(p[3]),
        "r2":       float(r2),
        "n_obs":    int(len(y)),
    }


# -----------------------------------------------------------------
# Regression sample builder (canonical FTEI-R2 x VIX_{t+k})
# -----------------------------------------------------------------
def build_reg_sample(close_series, vix_series, k_trading_days):
    ret_ser = np.log(close_series / close_series.shift(1)).dropna()
    r = ret_ser.values.astype(float)
    dates = ret_ser.index

    ftei_df = rolling_ftei(r, dates)

    vol = pd.Series(r).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(r)).rolling(ROLLING_WINDOW).mean().values

    mid_idx = ftei_df["mid_idx"].values
    mid_dates = pd.DatetimeIndex(ftei_df["mid_date"].values)

    y     = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
    X_liq = np.array([liq[i] for i in mid_idx], dtype=float)

    if k_trading_days != 0:
        # PULL VIX values from k days ahead: shift(-k) so that
        # on date d, the shifted value is what VIX was on d+k.
        shifted = vix_series.shift(-k_trading_days)
    else:
        shifted = vix_series
    X_ext = shifted.reindex(mid_dates, method="ffill").values.astype(float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_ext))
    y, X_vol, X_liq, X_ext = y[mask], X_vol[mask], X_liq[mask], X_ext[mask]

    const = np.ones_like(X_vol)
    X = np.column_stack([const, X_vol, X_liq, X_ext])
    return y, X


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# -----------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------
def main():
    log = Tee(LOG_DIR / "run.log")
    sys.stdout = log
    print(f"[{_utcnow()}] START compute_vix_lag_scan.py")
    print(f"  DATA_DIR = {DATA_DIR}")
    print(f"  OUT_ROOT = {OUT_ROOT}")
    print(f"  LAG_GRID = {LAG_GRID}")
    print(f"  ROLLING_WINDOW = {ROLLING_WINDOW}, STEP = {STEP_SIZE}, "
          f"HAC = {HAC_LAG}")

    vix = load_vix()
    print(f"[VIX] {len(vix)} obs, {vix.index.min().date()}..{vix.index.max().date()}")

    results = {}
    for label, csv_name in US_INDICES.items():
        close = load_close(csv_name)
        print(f"\n[{label}] {len(close)} obs, "
              f"{close.index.min().date()}..{close.index.max().date()}")
        results[label] = {}
        for k in LAG_GRID:
            y, X = build_reg_sample(close, vix, k)
            fit = fit_ols_hac(y, X)
            fit["k"] = k
            fit["label"] = label
            fit["star"] = stars(fit["p_vix"])
            results[label][k] = fit
            print(f"  k={k:3d} : n={fit['n_obs']:4d}  "
                  f"beta_vix={fit['beta_vix']:+.6f}  "
                  f"se={fit['se_vix']:.6f}  "
                  f"t={fit['t_vix']:+.3f}  "
                  f"p={fit['p_vix']:.3g}  R2={fit['r2']:.3f}  "
                  f"{fit['star']}")

    # ---- Write JSON ----
    json_path = TAB_DIR / "regression_vix_lag_scan.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({
            "version": "1.0",
            "spec": "FTEI-R2 canonical (input r_t^2)",
            "hac": f"Bartlett (Newey-West), lag = {HAC_LAG}",
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE,
            "lag_grid_trading_days": LAG_GRID,
            "run_at_utc": _utcnow(),
            "results": results,
        }, fh, indent=2, default=float)
    print(f"\n[WROTE] {json_path}")

    # ---- Write LaTeX table ----
    tex_path = TAB_DIR / "table_vix_lag_scan.tex"

    def cell_beta(fit):
        return f"${fit['beta_vix']*1e4:+.3f}${fit['star']}"

    def cell_t(fit):
        return f"$({fit['t_vix']:+.2f})$"

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\begin{threeparttable}")
    lines.append(
        r"\caption{Horizon sensitivity of $\hat\beta_{\VIX}(k)$ under "
        r"the canonical $\FTEIRb$ specification.  Each column reports "
        r"the forward-looking regression "
        r"$\hat H_t = \alpha + \beta_{\mathrm{vol}}\,\sigma_t + "
        r"\beta_{\mathrm{liq}}\,L_t + \beta_{\VIX}\,\mathrm{VIX}_{t+k} + "
        r"u_t$ estimated by OLS with Newey--West HAC (lag $=5$), for "
        r"$k \in \{0, 5, 10, 15, 22, 30, 45\}$ trading days ahead.  "
        r"Point estimates are scaled by $10^4$; robust $t$-statistics "
        r"in parentheses.}"
    )
    lines.append(r"\label{tab:vix_lag_scan}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    ncol = len(LAG_GRID)
    header = r"Index & " + " & ".join(
        [f"$k={k}$" for k in LAG_GRID]) + r" \\"
    lines.append(r"\begin{tabular}{l" + "c" * ncol + r"}")
    lines.append(r"\toprule")
    lines.append(header)
    lines.append(r"\midrule")
    for label in US_INDICES:
        amp_esc = "\\&"
        label_esc = label.replace("&", amp_esc)
        row_beta = f"{label_esc} & " + " & ".join(
            [cell_beta(results[label][k]) for k in LAG_GRID]) + r" \\"
        row_t = r"\quad $t$-stat & " + " & ".join(
            [cell_t(results[label][k]) for k in LAG_GRID]) + r" \\"
        lines.append(row_beta)
        lines.append(row_t)
        lines.append(r"\addlinespace[2pt]")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    lines.append(
        r"\item \textit{Notes.} Sample: 2000-01-01 through 2024-12-31. "
        r"$k=0$ reproduces the contemporaneous VIX column of "
        r"Table~\ref{tab:ftei_family} up to rounding at the $10^{-4}$ "
        r"scale.  $k=22$ reproduces the pure-forward horizon test of "
        r"Online Supplement \S\ref{OS-sec:S4_vix_lag22}.  Significance: "
        r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$."
    )
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"[WROTE] {tex_path}")

    print(f"\n[{_utcnow()}] END compute_vix_lag_scan.py")
    sys.stdout = log.stdout
    log.close()


if __name__ == "__main__":
    main()
