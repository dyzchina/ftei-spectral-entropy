"""
FTEI × Econometrica — Subsample Robustness (v1.2.SSE, ENDOGENOUS BREAK)
======================================================================
Paper:  "Market Efficiency in the Frequency Domain: The FTEI Family"
Author: Dr. Hongjun Gou + CherryClaw (Path B P0-1 fix)
Date:   2026-07-25

PURPOSE
-------
Companion to ftei_subsample.py, but using the ENDOGENOUS
Bai--Perron 2003 supF break dates identified in Online Supplement
S.4.2 instead of the exogenous 2008-08-31 crisis marker.

Endogenous break dates (from results_v2/robustness_ecametric):
    S&P 500          → 2019-09-12  (supF = 54.30)
    NASDAQ Composite → 2019-07-02  (supF = 42.71)
    Dow Jones        → 2019-09-12  (supF = 52.46)

For each index the two sub-periods are
    Pre-break:   2000-01-03 – break_date_minus_1
    Post-break:  break_date              – 2024-12-30

Rationale
---------
Referees at Econometrica-standard reviews will demand that the
Wald test for β_VIX stability be conducted at the DATA-DRIVEN
break date, not at an exogenous macro-marker.  This script provides
the primary Table (subsample @ 2019 break); ftei_subsample.py
provides the secondary "policy-oriented" Table (subsample @ 2008).

INDEPENDENCE STATEMENT
----------------------
This script does NOT import from ftei_main_v1_2.py.  Kernels re-declared,
identical to those in ftei_subsample.py (single source of truth via copy).

License: Open Financial Data License v1.0 — Academic Non-Commercial Use
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timedelta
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
OUT_ROOT = (HERE.parent / "results_v2" / "subsample_endogenous").resolve()
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"
for d in (FIG_DIR, TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
EPS = 1e-8

# Per-index endogenous break dates (Bai-Perron 2003 supF, Andrews-1993 trim π=0.15)
BREAK_DATES = {
    "S&P 500":          ("2019-09-12", "GSPC.csv"),
    "NASDAQ Composite": ("2019-07-02", "IXIC.csv"),
    "Dow Jones":        ("2019-09-12", "DJI.csv"),
}

SAMPLE_START = "2000-01-03"
SAMPLE_END   = "2024-12-30"


def per_index_subperiods(break_date_str: str):
    """Return {'Pre-2019': (t0,t1), 'Post-2019': (t2,t3)} with a 1-day gap."""
    bd = pd.Timestamp(break_date_str)
    return {
        "Pre-2019":  (SAMPLE_START, (bd - pd.Timedelta(days=1)).strftime("%Y-%m-%d")),
        "Post-2019": (bd.strftime("%Y-%m-%d"), SAMPLE_END),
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
# DATA + KERNELS (independent re-implementation, identical to ftei_subsample.py)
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


def wald_diff(beta1, se1, beta2, se2):
    diff = beta1 - beta2
    se_diff = np.sqrt(se1 ** 2 + se2 ** 2)
    z = diff / se_diff if se_diff > 0 else np.nan
    from scipy.stats import norm
    p_two = 2.0 * (1.0 - norm.cdf(abs(z))) if np.isfinite(z) else np.nan
    return float(diff), float(se_diff), float(z), float(p_two)


# ─────────────────────────────────────────────────────────────
# LaTeX
# ─────────────────────────────────────────────────────────────
def latex_subsample_table(all_reg, wald, out_path: Path):
    L = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{Subsample robustness at the \textbf{endogenous} Bai--Perron break date: "
             r"$\hat\beta_{\VIX}$ across the pre- and post-2019 subsamples. "
             r"The canonical $\FTEIRb$ panel is reported first; "
             r"the $\FTEIM$ and $\FTEIRa$ panels are robustness cross-checks.}")
    L.append(r"\label{tab:subsample_endog}")
    L.append(r"\footnotesize")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{lccccc}")
    L.append(r"\toprule")
    L.append(r"Index & Break date & Pre-break $\hat\beta_{\VIX}$ & Post-break $\hat\beta_{\VIX}$ & $\Delta\beta$ & Wald $p$ \\")
    L.append(r"\midrule")

    for spec_name, spec_key in [
        (r"\FTEIRb", "FTEI-R2"),
        (r"\FTEIM", "FTEI-M"),
        (r"\FTEIRa", "FTEI-R1"),
    ]:
        L.append(fr"\multicolumn{{6}}{{l}}{{\textit{{Panel: }}${spec_name}$}} \\")
        L.append(r"\midrule")
        for idx, (bd, _) in BREAK_DATES.items():
            pre_key = ("Pre-2019", spec_key, idx)
            pst_key = ("Post-2019", spec_key, idx)
            if pre_key not in all_reg or pst_key not in all_reg:
                continue
            pre = all_reg[pre_key]
            pst = all_reg[pst_key]
            w = wald[(spec_key, idx)]
            idx_esc = idx.replace("&", r"\&")
            L.append(
                f"{idx_esc} & {bd} & "
                f"${pre['beta_vix']:+.5f}^{{{stars(pre['p_vix'])}}}$\\,$({pre['se_vix']:.5f})$ & "
                f"${pst['beta_vix']:+.5f}^{{{stars(pst['p_vix'])}}}$\\,$({pst['se_vix']:.5f})$ & "
                f"${w['diff']:+.5f}$ & "
                f"{w['p_two']:.3f} \\\\"
            )
        L.append(r"\midrule")

    # remove trailing \midrule and close
    while L and L[-1] == r"\midrule":
        L.pop()
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} Break dates are the argmax of the Bai--Perron 2003 supF statistic "
             r"under Andrews-1993 trim $\pi = 0.15$; see Online Supplement S.4.2. "
             r"Sub-periods: 2000-01-03 up to the day before the break (Pre-break); "
             r"break date to 2024-12-30 (Post-break). "
             r"HAC standard errors (Newey--West, lag $=5$) in parentheses next to each estimate. "
             r"The Wald test on $\Delta\beta$ treats the two sub-sample HAC estimators as independent. "
             r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    out_path.write_text("\n".join(L), encoding="utf-8")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    log_path = LOG_DIR / "run_subsample_endog.log"
    tee = Tee(log_path); sys.stdout = tee
    try:
        print("=" * 74)
        print(f"  FTEI Subsample (v1.2.SSE) — ENDOGENOUS Bai-Perron 2019 break")
        print(f"  Start (UTC): {_utcnow()}")
        print("=" * 74)

        vix = load_vix()
        print(f"\n[VIX] {len(vix)} obs total")

        all_reg = {}   # (period, spec, index)
        all_series = {}

        for idx, (break_date_str, csv_name) in BREAK_DATES.items():
            close_full = load_close(csv_name)
            SUB_PERIODS = per_index_subperiods(break_date_str)
            print(f"\n>>> {idx} ({csv_name}): {len(close_full)} obs total, break @ {break_date_str}")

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

        # Wald tests across all 3 specs × 3 indices
        wald = {}
        for spec in SPECS:
            for idx in BREAK_DATES:
                pre = all_reg.get(("Pre-2019", spec, idx))
                pst = all_reg.get(("Post-2019", spec, idx))
                if pre is None or pst is None:
                    continue
                d, se, z, p = wald_diff(pre["beta_vix"], pre["se_vix"],
                                        pst["beta_vix"], pst["se_vix"])
                wald[(spec, idx)] = {"diff": d, "se": se, "z": z, "p_two": p}
                print(f"\n  Wald(pre=post) {spec} {idx}: Δβ={d:+.5f}, z={z:+.2f}, p={p:.3f}")

        # Save regression CSV
        rows = []
        for (period, spec, idx), r in all_reg.items():
            rows.append({"period": period, "spec": spec, "index": idx, **r})
        pd.DataFrame(rows).to_csv(TAB_DIR / "regression_subsample_endog.csv", index=False)
        print(f"\n  [Saved] tables/regression_subsample_endog.csv")

        latex_subsample_table(all_reg, wald, TAB_DIR / "table_subsample_endog.tex")
        print(f"  [Saved] tables/table_subsample_endog.tex")

        # Canonical JSON
        canonical = {
            "version": "1.2.SSE",
            "component": "Subsample @ endogenous Bai-Perron 2019 break",
            "executed_by": "CherryClaw",
            "run_at_utc": _utcnow(),
            "break_dates": {k: v[0] for k, v in BREAK_DATES.items()},
            "sample_start": SAMPLE_START,
            "sample_end": SAMPLE_END,
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE,
            "hac_lags": HAC_LAGS,
            "specs": {s: SPECS[s][1] for s in SPECS},
            "indices": list(BREAK_DATES.keys()),
            "results": {
                f"{period}||{spec}||{idx}": {
                    "n_windows": int(len(all_series[(period, spec, idx)])),
                    "regression": all_reg[(period, spec, idx)],
                }
                for (period, spec, idx) in all_reg
            },
            "wald_tests": {f"{s}||{i}": w for (s, i), w in wald.items()},
        }
        with open(TAB_DIR / "canonical_results_subsample_endog.json", "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, default=str)
        print(f"  [Saved] tables/canonical_results_subsample_endog.json")

        # Verdict
        print("\n" + "=" * 74)
        print("  ENDOGENOUS SUBSAMPLE VERDICT")
        print("=" * 74)
        for spec in SPECS:
            for idx in BREAK_DATES:
                w = wald.get((spec, idx))
                if w is None: continue
                hint = "STABLE" if w["p_two"] > 0.10 else "REGIME SHIFT"
                print(f"  {spec:8s} {idx:20s} Wald p={w['p_two']:.3f}  --> {hint}")
        print(f"\n  Done at (UTC): {_utcnow()}")
        print("=" * 74)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
