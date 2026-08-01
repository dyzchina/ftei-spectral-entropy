"""
FTEI × Econometrica — Cross-Country Robustness (v1.2.CC)
========================================================
Paper:  "Market Efficiency in the Frequency Domain: The FTEI Family"
Author: Dr. Hongjun Gou
Date:   2026-07-20

PURPOSE
-------
Extend the FTEI-family evidence from 3 US indices to 6 international
markets, testing whether β_vix < 0 is a US-specific artefact or a
universal property of equity return spectra.

MARKETS
-------
Region      Index                Ticker CSV        Local VIX proxy
Europe      DAX 30               GDAXI.csv         (uses CBOE VIX)
Europe      FTSE 100             FTSE.csv          (uses CBOE VIX)
Europe      CAC 40               FCHI.csv          (uses CBOE VIX)
Asia        Nikkei 225           N225.csv          (uses CBOE VIX)
Asia        Hang Seng            HSI.csv           (uses CBOE VIX)
Asia        Shanghai Composite   000001_SS.csv     (uses CBOE VIX)

CBOE VIX is a globally-followed benchmark; the empirical literature
(Rey 2015, "global financial cycle") documents that VIX shocks
propagate to all major markets contemporaneously.  We use it as the
common risk proxy across all countries.

INDEPENDENCE STATEMENT
----------------------
This script does NOT import from ftei_main_v1_2.py.  Kernels are
re-declared for methodological independence.

License: Open Financial Data License v1.0 — Academic Non-Commercial Use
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
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
OUT_ROOT = (HERE.parent / "results_v2" / "international").resolve()
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"
for d in (FIG_DIR, TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"
EPS = 1e-8

INTL_MARKETS = {
    "DAX 30":              ("GDAXI.csv",     "Europe"),
    "FTSE 100":            ("FTSE.csv",      "Europe"),
    "CAC 40":              ("FCHI.csv",      "Europe"),
    "Nikkei 225":          ("N225.csv",      "Asia"),
    "Hang Seng":           ("HSI.csv",       "Asia"),
    "Shanghai Composite":  ("000001_SS.csv", "Asia"),
}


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
# DATA LOADERS  (independent copy)
# ─────────────────────────────────────────────────────────────
def load_returns(csv_name: str) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    path = DATA_DIR / csv_name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path, skiprows=[1, 2])
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    close = close.loc[SAMPLE_START:SAMPLE_END]
    if len(close) < 500:
        raise ValueError(f"{csv_name}: only {len(close)} observations")
    ser = np.log(close / close.shift(1)).dropna()
    return ser.values.astype(float), ser.index


def load_vix() -> pd.Series:
    path = DATA_DIR / "VIXCLS.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    vix = pd.to_numeric(df["VIXCLS"], errors="coerce")
    return vix.loc[SAMPLE_START:SAMPLE_END].ffill().dropna()


# ─────────────────────────────────────────────────────────────
# FTEI kernels — independent re-implementation
# ─────────────────────────────────────────────────────────────
def _shannon(p: np.ndarray) -> float:
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x: np.ndarray) -> float:
    n = len(x)
    if n < 4: return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan
    p = S / tot
    H = _shannon(p)
    Hmax = np.log(len(p))
    return float(np.clip(H / (Hmax + 1e-12), 0.0, 1.0))


def ftei_M(r):  return _spectral_ftei(np.log(np.abs(r) + EPS))
def ftei_R1(r): return _spectral_ftei(np.abs(r))
def ftei_R2(r): return _spectral_ftei(r * r)


SPECS: dict[str, Tuple[Callable, str]] = {
    "FTEI-M":  (ftei_M,  "log|r_t|"),
    "FTEI-R1": (ftei_R1, "|r_t|"),
    "FTEI-R2": (ftei_R2, "r_t^2"),
}


# ─────────────────────────────────────────────────────────────
# Rolling + regression
# ─────────────────────────────────────────────────────────────
def rolling_ftei(r: np.ndarray, dates: pd.DatetimeIndex, kernel) -> pd.DataFrame:
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "start_idx": s, "mid_idx": mid,
            "mid_date": dates[mid],
            "FTEI": kernel(r[s:s + ROLLING_WINDOW]),
        })
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


def regression(ftei_df, returns, vix):
    vol = pd.Series(returns).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(returns)).rolling(ROLLING_WINDOW).mean().values
    mid_idx = ftei_df["mid_idx"].values
    mid_dates = pd.DatetimeIndex(ftei_df["mid_date"].values)

    y = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
    X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
    X_vix = vix.reindex(mid_dates, method="ffill").values.astype(float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y, X_vol, X_liq, X_vix = y[mask], X_vol[mask], X_liq[mask], X_vix[mask]

    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return {
        "n_obs":    int(m.nobs),
        "alpha":    float(m.params[0]), "se_alpha": float(m.bse[0]),
        "beta_vol": float(m.params[1]), "se_vol":   float(m.bse[1]),
        "beta_liq": float(m.params[2]), "se_liq":   float(m.bse[2]),
        "beta_vix": float(m.params[3]), "se_vix":   float(m.bse[3]),
        "t_vix":    float(m.tvalues[3]), "p_vix":   float(m.pvalues[3]),
        "r2":       float(m.rsquared),
    }


def stars(p): return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# ─────────────────────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────────────────────
REGION_COLORS = {"Europe": "steelblue", "Asia": "darkorange"}


def plot_beta_vix_intl(all_reg: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    markets = list(INTL_MARKETS.keys())
    positions = np.arange(len(markets))
    width = 0.27

    for i, spec in enumerate(("FTEI-M", "FTEI-R1", "FTEI-R2")):
        betas = [all_reg[(spec, m)]["beta_vix"] for m in markets]
        ses   = [all_reg[(spec, m)]["se_vix"]   for m in markets]
        ax.bar(positions + (i - 1) * width, betas,
               yerr=1.96 * np.array(ses), capsize=3, width=width * 0.9,
               label=spec, alpha=0.85, edgecolor="black", linewidth=0.4)

    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(markets, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel(r"$\beta_{\mathrm{vix}}$ (with 95% CI)")
    ax.set_title(r"Cross-country: $\beta_{\mathrm{vix}}$ across 6 international indices × 3 FTEI specs",
                 fontsize=11)
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────
# LaTeX table
# ─────────────────────────────────────────────────────────────
def latex_intl_table(all_reg: dict, out_path: Path):
    L = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{Cross-country robustness: FTEI-family $\beta_{\VIX}$ estimates}")
    L.append(r"\label{tab:intl}")
    L.append(r"\small")
    L.append(r"\begin{tabular}{llccc}")
    L.append(r"\toprule")
    L.append(r"Market & Region & $\beta_{\VIX}$ (FTEI-M) & $\beta_{\VIX}$ (FTEI-R1) & $\beta_{\VIX}$ (FTEI-R2) \\")
    L.append(r"\midrule")

    for market, (_, region) in INTL_MARKETS.items():
        row = f"{market} & {region}"
        for spec in ("FTEI-M", "FTEI-R1", "FTEI-R2"):
            r = all_reg[(spec, market)]
            row += (f" & ${r['beta_vix']:+.5f}^{{{stars(r['p_vix'])}}}$"
                    f"\\;$({r['se_vix']:.5f})$")
        row += r" \\"
        L.append(row)

    # Signs summary row
    total = 3 * len(INTL_MARKETS)
    neg = sum(1 for spec in SPECS for m in INTL_MARKETS if all_reg[(spec, m)]["beta_vix"] < 0)
    neg_sig = sum(1 for spec in SPECS for m in INTL_MARKETS
                  if all_reg[(spec, m)]["beta_vix"] < 0 and all_reg[(spec, m)]["p_vix"] < 0.05)
    L.append(r"\midrule")
    L.append(f"\\multicolumn{{5}}{{l}}{{Negative $\\beta$: {neg}/{total}. "
             f"Negative \\& $p<0.05$: {neg_sig}/{total}.}} \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} HAC standard errors (Newey--West, lag $=5$) "
             r"in parentheses. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$. "
             r"Sample: 2000-01-03 to 2024-12-30. CBOE VIX is used as the global "
             r"risk-appetite proxy for all markets (Rey, 2015). "
             r"$\FTEI_t = \alpha + \beta_{\mathrm{vol}}\RV_t + "
             r"\beta_{\mathrm{liq}}\Liq_t + \beta_{\VIX}\VIX_t + \varepsilon_t$.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    out_path.write_text("\n".join(L), encoding="utf-8")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    log_path = LOG_DIR / "run_intl.log"
    tee = Tee(log_path); sys.stdout = tee
    try:
        print("=" * 74)
        print(f"  FTEI Cross-Country (v1.2.CC) — 6 markets × 3 specs")
        print(f"  Start (UTC): {_utcnow()}")
        print("=" * 74)

        vix = load_vix()
        print(f"\n[VIX] {len(vix)} obs, {vix.index.min().date()} → {vix.index.max().date()}")

        all_reg = {}
        all_series = {}

        for market, (csv_name, region) in INTL_MARKETS.items():
            r, dates = load_returns(csv_name)
            print(f"\n>>> {market} [{region}] {csv_name}: {len(r)} obs "
                  f"({dates[0].date()} → {dates[-1].date()})")

            for spec, (kernel, _) in SPECS.items():
                df = rolling_ftei(r, dates, kernel)
                reg = regression(df, r, vix)
                all_series[(spec, market)] = df
                all_reg[(spec, market)] = reg
                print(f"  {spec:8s}  FTEI mean={df['FTEI'].mean():.4f}  "
                      f"β_vix={reg['beta_vix']:+.5f}{stars(reg['p_vix']):3s} "
                      f"(t={reg['t_vix']:+.2f})  R²={reg['r2']:.3f}")

        # Save regression CSV
        reg_rows = []
        for (spec, m), r in all_reg.items():
            reg_rows.append({"spec": spec, "market": m,
                             "region": INTL_MARKETS[m][1], **r})
        pd.DataFrame(reg_rows).to_csv(TAB_DIR / "regression_intl.csv", index=False)
        print(f"\n  [Saved] tables/regression_intl.csv")

        # Save rolling CSV
        rolling_all = []
        for (spec, m), df in all_series.items():
            rolling_all.append(df.assign(spec=spec, market=m))
        pd.concat(rolling_all, ignore_index=True).to_csv(
            TAB_DIR / "ftei_intl_rolling.csv", index=False)
        print(f"  [Saved] tables/ftei_intl_rolling.csv")

        # LaTeX table
        latex_intl_table(all_reg, TAB_DIR / "table_intl.tex")
        print(f"  [Saved] tables/table_intl.tex")

        # Figure
        plot_beta_vix_intl(all_reg, FIG_DIR / "beta_vix_intl.png")
        print(f"  [Saved] figures/beta_vix_intl.png")

        # Canonical JSON
        canonical = {
            "version": "1.2.CC",
            "component": "Cross-country (6 intl markets)",
            "executed_by": "CherryClaw",
            "run_at_utc": _utcnow(),
            "sample_start": SAMPLE_START,
            "sample_end": SAMPLE_END,
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE,
            "hac_lags": HAC_LAGS,
            "specs": {s: SPECS[s][1] for s in SPECS},
            "markets": {m: {"csv": c, "region": g}
                        for m, (c, g) in INTL_MARKETS.items()},
            "results": {
                f"{spec}||{market}": {
                    "ftei_stats": {
                        "n_windows": int(len(all_series[(spec, market)])),
                        "ftei_mean": float(all_series[(spec, market)]["FTEI"].mean()),
                        "ftei_std":  float(all_series[(spec, market)]["FTEI"].std()),
                    },
                    "regression": all_reg[(spec, market)],
                } for spec in SPECS for market in INTL_MARKETS
            }
        }
        with open(TAB_DIR / "canonical_results_intl.json", "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, default=str)
        print(f"  [Saved] tables/canonical_results_intl.json")

        # Verdict
        print("\n" + "=" * 74)
        print("  CROSS-COUNTRY VERDICT")
        print("=" * 74)
        total = 3 * len(INTL_MARKETS)
        neg = sum(1 for spec in SPECS for m in INTL_MARKETS if all_reg[(spec, m)]["beta_vix"] < 0)
        sig = sum(1 for spec in SPECS for m in INTL_MARKETS
                  if all_reg[(spec, m)]["beta_vix"] < 0 and all_reg[(spec, m)]["p_vix"] < 0.05)
        strict = sum(1 for spec in SPECS for m in INTL_MARKETS
                     if all_reg[(spec, m)]["beta_vix"] < 0 and all_reg[(spec, m)]["p_vix"] < 0.01)
        print(f"  β_vix < 0:              {neg}/{total}")
        print(f"  β_vix < 0 AND p<0.05:   {sig}/{total}")
        print(f"  β_vix < 0 AND p<0.01:   {strict}/{total}")
        print(f"\n  Done at (UTC): {_utcnow()}")
        print("=" * 74)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
