"""
FTEI × Econometrica — Subsample Robustness (v1.2.SS)
====================================================
Paper:  "Market Efficiency in the Frequency Domain: The FTEI Family"
Author: Dr. Hongjun Gou
Date:   2026-07-20

PURPOSE
-------
Split the 2000-2024 sample into two economically distinct sub-periods:
    Pre-crisis:  2000-01-03 – 2008-08-31  (~ 8.7 years)
    Post-crisis: 2008-10-01 – 2024-12-30  (~ 16.3 years)
The month of September 2008 (containing Lehman's collapse on Sep-15) is
excluded as a transition period.  We ask whether the negative volatility-
frequency link is stable across regime shifts (Great Moderation vs
Post-GFC monetary framework).

INDEPENDENCE STATEMENT
----------------------
This script does NOT import from ftei_main_v1_2.py.  Kernels re-declared.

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
OUT_ROOT = (HERE.parent / "results_v2" / "subsample").resolve()
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"
for d in (FIG_DIR, TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
EPS = 1e-8

SUB_PERIODS = {
    "Pre-2008":  ("2000-01-03", "2008-08-31"),
    "Post-2008": ("2008-10-01", "2024-12-30"),
}

US_INDICES = {
    "S&P 500":          "GSPC.csv",
    "NASDAQ Composite": "IXIC.csv",
    "Dow Jones":        "DJI.csv",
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
# DATA + KERNELS (independent re-implementation)
# ─────────────────────────────────────────────────────────────
def load_close(csv_name: str) -> pd.Series:
    path = DATA_DIR / csv_name
    df = pd.read_csv(path, skiprows=[1, 2])
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return pd.to_numeric(df["Close"], errors="coerce").dropna()


def load_vix() -> pd.Series:
    path = DATA_DIR / "VIXCLS.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return pd.to_numeric(df["VIXCLS"], errors="coerce").ffill().dropna()


def _shannon(p):
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x):
    n = len(x)
    if n < 4: return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan
    p = S / tot
    return float(np.clip(_shannon(p) / (np.log(len(p)) + 1e-12), 0.0, 1.0))


def ftei_M(r):  return _spectral_ftei(np.log(np.abs(r) + EPS))
def ftei_R1(r): return _spectral_ftei(np.abs(r))
def ftei_R2(r): return _spectral_ftei(r * r)


SPECS: dict[str, Tuple[Callable, str]] = {
    "FTEI-M":  (ftei_M,  "log|r_t|"),
    "FTEI-R1": (ftei_R1, "|r_t|"),
    "FTEI-R2": (ftei_R2, "r_t^2"),
}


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

    if len(y) < 30:
        return None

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
# Chow-like joint test on β_vix across sub-periods
# ─────────────────────────────────────────────────────────────
def wald_diff(beta1, se1, beta2, se2):
    """Wald test of H0: β1 = β2 (assumes independence of the two sub-sample HAC estimates)."""
    diff = beta1 - beta2
    se_diff = np.sqrt(se1 ** 2 + se2 ** 2)
    z = diff / se_diff if se_diff > 0 else np.nan
    from scipy.stats import norm
    p_two = 2.0 * (1.0 - norm.cdf(abs(z))) if np.isfinite(z) else np.nan
    return float(diff), float(se_diff), float(z), float(p_two)


# ─────────────────────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────────────────────
def plot_subsample(all_reg: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    positions = np.arange(len(US_INDICES))
    width = 0.35
    palette = {"Pre-2008": "#c94b4b", "Post-2008": "#4b6cc9"}

    for i, period in enumerate(SUB_PERIODS):
        betas, ses = [], []
        for idx in US_INDICES:
            r = all_reg[(period, "FTEI-M", idx)]
            betas.append(r["beta_vix"])
            ses.append(r["se_vix"])
        ax.bar(positions + (i - 0.5) * width, betas,
               yerr=1.96 * np.array(ses), capsize=4, width=width,
               label=period, color=palette[period], alpha=0.85,
               edgecolor="black", linewidth=0.4)

    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(list(US_INDICES.keys()), fontsize=10)
    ax.set_ylabel(r"$\beta_{\mathrm{vix}}$ (FTEI-M, 95% CI)")
    ax.set_title(r"Subsample stability of $\beta_{\mathrm{vix}}$: Pre-2008 vs Post-2008 (US indices)")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────
# LaTeX
# ─────────────────────────────────────────────────────────────
def latex_subsample_table(all_reg: dict, wald: dict, out_path: Path):
    L = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{Subsample robustness: Pre-2008 vs Post-2008 (FTEI-M)}")
    L.append(r"\label{tab:subsample}")
    L.append(r"\small")
    L.append(r"\begin{tabular}{lcccc}")
    L.append(r"\toprule")
    L.append(r"Index & Pre-2008 $\beta_{\VIX}$ & Post-2008 $\beta_{\VIX}$ & $\Delta\beta$ & Wald $p$-value \\")
    L.append(r"\midrule")

    for idx in US_INDICES:
        pre = all_reg[("Pre-2008",  "FTEI-M", idx)]
        pst = all_reg[("Post-2008", "FTEI-M", idx)]
        w = wald[idx]
        L.append(
            f"{idx} & "
            f"${pre['beta_vix']:+.5f}^{{{stars(pre['p_vix'])}}}$ "
            f"$({pre['se_vix']:.5f})$ & "
            f"${pst['beta_vix']:+.5f}^{{{stars(pst['p_vix'])}}}$ "
            f"$({pst['se_vix']:.5f})$ & "
            f"${w['diff']:+.5f}$ & "
            f"{w['p_two']:.3f} \\\\"
        )
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} Sub-periods: 2000-01-03 to 2008-08-31 (Pre-2008) "
             r"and 2008-10-01 to 2024-12-30 (Post-2008); the intervening month is "
             r"treated as a transition and excluded. HAC standard errors "
             r"(Newey--West, lag $=5$). The Wald test on $\Delta\beta = "
             r"\beta_{\VIX}^{\text{pre}}-\beta_{\VIX}^{\text{post}}$ assumes "
             r"independence of the two sub-sample estimators. "
             r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    out_path.write_text("\n".join(L), encoding="utf-8")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    log_path = LOG_DIR / "run_subsample.log"
    tee = Tee(log_path); sys.stdout = tee
    try:
        print("=" * 74)
        print(f"  FTEI Subsample (v1.2.SS) — Pre-2008 vs Post-2008")
        print(f"  Start (UTC): {_utcnow()}")
        print("=" * 74)

        vix = load_vix()
        print(f"\n[VIX] {len(vix)} obs total")

        all_reg = {}   # (period, spec, index)
        all_series = {}

        for idx, csv_name in US_INDICES.items():
            close_full = load_close(csv_name)
            print(f"\n>>> {idx} ({csv_name}): {len(close_full)} obs total")

            for period, (t0, t1) in SUB_PERIODS.items():
                close = close_full.loc[t0:t1]
                ret = np.log(close / close.shift(1)).dropna()
                r = ret.values.astype(float)
                dates = ret.index
                if len(r) < ROLLING_WINDOW + STEP_SIZE:
                    print(f"  [{period}] too few obs ({len(r)}), skipping.")
                    continue

                print(f"  [{period}] {t0} → {t1}: {len(r)} obs "
                      f"({dates[0].date()} → {dates[-1].date()})")

                for spec, (kernel, _) in SPECS.items():
                    df = rolling_ftei(r, dates, kernel)
                    if len(df) < 20:
                        print(f"    {spec}: only {len(df)} FTEI windows, skipping.")
                        continue
                    reg = regression(df, r, vix)
                    all_series[(period, spec, idx)] = df
                    all_reg[(period, spec, idx)] = reg
                    print(f"    {spec:8s}  n_windows={len(df):4d}  "
                          f"β_vix={reg['beta_vix']:+.5f}{stars(reg['p_vix']):3s} "
                          f"(t={reg['t_vix']:+.2f})  R²={reg['r2']:.3f}")

        # Wald tests (FTEI-M only)
        wald = {}
        for idx in US_INDICES:
            pre = all_reg[("Pre-2008", "FTEI-M", idx)]
            pst = all_reg[("Post-2008", "FTEI-M", idx)]
            d, se, z, p = wald_diff(pre["beta_vix"], pre["se_vix"],
                                    pst["beta_vix"], pst["se_vix"])
            wald[idx] = {"diff": d, "se": se, "z": z, "p_two": p}
            print(f"\n  Wald(pre=post) {idx}: Δβ={d:+.5f}, z={z:+.2f}, p={p:.3f}")

        # Save regression CSV
        rows = []
        for (period, spec, idx), r in all_reg.items():
            rows.append({"period": period, "spec": spec, "index": idx, **r})
        pd.DataFrame(rows).to_csv(TAB_DIR / "regression_subsample.csv", index=False)
        print(f"\n  [Saved] tables/regression_subsample.csv")

        # LaTeX
        latex_subsample_table(all_reg, wald, TAB_DIR / "table_subsample.tex")
        print(f"  [Saved] tables/table_subsample.tex")

        # Figure (FTEI-M focus)
        plot_subsample(all_reg, FIG_DIR / "beta_vix_subsample.png")
        print(f"  [Saved] figures/beta_vix_subsample.png")

        # Canonical JSON
        canonical = {
            "version": "1.2.SS",
            "component": "Subsample (Pre-2008 vs Post-2008)",
            "executed_by": "CherryClaw",
            "run_at_utc": _utcnow(),
            "sub_periods": SUB_PERIODS,
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE,
            "hac_lags": HAC_LAGS,
            "specs": {s: SPECS[s][1] for s in SPECS},
            "indices": list(US_INDICES.keys()),
            "results": {
                f"{period}||{spec}||{idx}": {
                    "n_windows": int(len(all_series[(period, spec, idx)])),
                    "regression": all_reg[(period, spec, idx)],
                }
                for (period, spec, idx) in all_reg
            },
            "wald_tests": wald,
        }
        with open(TAB_DIR / "canonical_results_subsample.json", "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, default=str)
        print(f"  [Saved] tables/canonical_results_subsample.json")

        # Verdict
        print("\n" + "=" * 74)
        print("  SUBSAMPLE VERDICT")
        print("=" * 74)
        neg_sig = 0; total = 0
        for period in SUB_PERIODS:
            for spec in SPECS:
                for idx in US_INDICES:
                    r = all_reg.get((period, spec, idx))
                    if r is None: continue
                    total += 1
                    if r["beta_vix"] < 0 and r["p_vix"] < 0.05:
                        neg_sig += 1
        print(f"  β_vix<0 & p<0.05: {neg_sig}/{total}")
        for idx in US_INDICES:
            w = wald[idx]
            hint = "STABLE" if w["p_two"] > 0.10 else "regime shift"
            print(f"  {idx:20s} Wald p={w['p_two']:.3f}  --> {hint}")
        print(f"\n  Done at (UTC): {_utcnow()}")
        print("=" * 74)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
