"""
FTEI x Econometrica -- Andrews (1993) HAC Bandwidth (v1.2.HAC)
==============================================================
Paper:  "Market Efficiency in the Frequency Domain: The FTEI Family"
Author: Dr. Hongjun Gou + CherryClaw (Path B P0-3)
Date:   2026-07-25

PURPOSE
-------
Replaces the baseline Newey-West Bartlett HAC with fixed maxlags=5 by a
data-driven plug-in bandwidth per Andrews (1993, Econometrica, 59(3)),

    Bartlett:  M* = 1.1447 * [alpha(1) * T]^{1/3}
    QS:        M* = 1.3221 * [alpha(2) * T]^{1/5}

where alpha(q) is the pilot spectral density constant computed from
AR(1) fits to the OLS "score" moments (X * u).  The intercept column
is excluded from the alpha aggregation per Andrews (1993, p. 835).

Reports side-by-side the canonical FTEI-R2 regression under
(i) baseline Bartlett, lag=5;
(ii) Andrews Bartlett auto;
(iii) Andrews QS auto.

INDEPENDENCE STATEMENT
----------------------
No import from ftei_main_v1_2.py or other scripts.  HAC is implemented
manually (kernel-consistent with the plug-in bandwidth), so results are
directly comparable across kernels.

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
OUT_ROOT = (HERE.parent / "results_v2" / "robustness_ecametric").resolve()
TAB_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"
for d in (TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 252
STEP_SIZE = 5
EPS = 1e-8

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
# DATA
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
# Manual OLS + HAC covariance (kernel-consistent)
# -----------------------------------------------------------------
def kernel_weight(z, kernel):
    """Standard HAC kernels (Andrews 1993 Table I) evaluated at z."""
    az = abs(z)
    if kernel == "bartlett":
        return 1.0 - az if az < 1.0 else 0.0
    if kernel == "parzen":
        if az <= 0.5:
            return 1.0 - 6.0 * az * az + 6.0 * az * az * az
        if az <= 1.0:
            return 2.0 * (1.0 - az) ** 3
        return 0.0
    if kernel == "qs":
        if z == 0.0:
            return 1.0
        zz = 6.0 * np.pi * z / 5.0
        return (25.0 / (12.0 * np.pi ** 2 * z ** 2)) * (np.sin(zz) / zz - np.cos(zz))
    raise ValueError(f"Unknown kernel: {kernel}")


def hac_covariance(X, u, kernel, M):
    """Newey-West / Andrews sandwich HAC covariance.

    V = T * (X'X)^{-1} S (X'X)^{-1},
    S = Gamma_0 + sum_{j=1}^{J} k(j/M) (Gamma_j + Gamma_j').

    Truncation J = M for Bartlett/Parzen (compact support), and
    J = min(T-1, max(5M, 30)) for QS (fast-decaying but non-compact).
    """
    T, k = X.shape
    scores = X * u[:, None]
    Gamma_0 = (scores.T @ scores) / T
    S = Gamma_0.copy()
    if kernel == "qs":
        J = int(min(T - 1, max(5 * M, 30)))
    else:
        J = int(M)
    for j in range(1, J + 1):
        w = kernel_weight(j / M, kernel)
        if abs(w) < 1e-14:
            continue
        G_j = (scores[j:].T @ scores[:-j]) / T
        S += w * (G_j + G_j.T)
    XX_inv = np.linalg.inv(X.T @ X)
    V = T * (XX_inv @ S @ XX_inv)
    return V, S


def fit_ols_hac(y, X, kernel, M):
    """OLS with kernel-consistent HAC covariance."""
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    u = y - X @ beta
    V, _ = hac_covariance(X, u, kernel, M)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t = beta / se
    p = 2.0 * (1.0 - norm.cdf(np.abs(t)))
    yss = float(np.sum((y - y.mean()) ** 2))
    rss = float(np.sum(u ** 2))
    r2 = 1.0 - rss / yss if yss > 0 else np.nan
    return {
        "beta_vix": float(beta[3]),
        "se_vix":   float(se[3]),
        "t_vix":    float(t[3]),
        "p_vix":    float(p[3]),
        "r2":       float(r2),
        "n_obs":    int(len(y)),
        "maxlags":  int(M),
        "kernel":   kernel,
    }


# -----------------------------------------------------------------
# Andrews (1993) plug-in bandwidth
# -----------------------------------------------------------------
def andrews_bandwidth(X, u, kernel):
    """Andrews (1993) plug-in bandwidth for Bartlett or QS/Parzen kernels.

    Returns dict with M_star, M (rounded, >=1), alpha_q, rho_bar.
    Intercept (column 0) is excluded from the alpha aggregation.
    """
    T, k = X.shape
    scores = X * u[:, None]
    weights = np.ones(k)
    weights[0] = 0.0  # exclude intercept

    num = 0.0
    den = 0.0
    rhos = []
    for j in range(k):
        if weights[j] == 0.0:
            continue
        s = scores[:, j]
        s_lag = s[:-1]
        s_now = s[1:]
        denom_ar = float(np.sum(s_lag * s_lag))
        if denom_ar < 1e-24:
            continue
        rho = float(np.sum(s_lag * s_now) / denom_ar)
        rho = float(np.clip(rho, -0.98, 0.98))
        sigma2 = float(np.mean((s_now - rho * s_lag) ** 2))
        rhos.append(rho)
        if kernel == "bartlett":
            num_j = 4.0 * rho ** 2 * sigma2 ** 2 / ((1.0 - rho) ** 6 * (1.0 + rho) ** 2)
        else:
            num_j = 4.0 * rho ** 2 * sigma2 ** 2 / (1.0 - rho) ** 8
        den_j = sigma2 ** 2 / (1.0 - rho) ** 4
        num += weights[j] * num_j
        den += weights[j] * den_j
    alpha_q = num / den if den > 0.0 else 0.0

    if kernel == "bartlett":
        M_star = 1.1447 * (alpha_q * T) ** (1.0 / 3.0)
    elif kernel == "qs":
        M_star = 1.3221 * (alpha_q * T) ** (1.0 / 5.0)
    elif kernel == "parzen":
        M_star = 2.6614 * (alpha_q * T) ** (1.0 / 5.0)
    else:
        raise ValueError(kernel)

    M = max(1, int(np.round(M_star)))
    return {
        "M_star": float(M_star),
        "M":      int(M),
        "alpha_q": float(alpha_q),
        "rho_bar": float(np.mean(rhos)) if rhos else float("nan"),
        "kernel": kernel,
    }


# -----------------------------------------------------------------
# Build regression sample (canonical FTEI-R2)
# -----------------------------------------------------------------
def build_reg_sample(close_series, vix):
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
    X_vix = vix.reindex(mid_dates, method="ffill").values.astype(float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y     = y[mask]
    X_vol = X_vol[mask]
    X_liq = X_liq[mask]
    X_vix = X_vix[mask]

    const = np.ones_like(X_vol)
    X = np.column_stack([const, X_vol, X_liq, X_vix])
    return y, X


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# -----------------------------------------------------------------
# LaTeX
# -----------------------------------------------------------------
def latex_hac_andrews(all_reg, all_bw, out_path):
    L = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{HAC bandwidth robustness for $\hat\beta_{\VIX}$ "
             r"under the canonical $\FTEIRb$ specification. ``Baseline'' "
             r"uses the Newey--West Bartlett kernel with the fixed lag "
             r"$=5$ maintained throughout the paper. ``Andrews Bartlett'' "
             r"replaces the fixed lag with the plug-in optimal bandwidth "
             r"$M^{\star} = 1.1447 \, (\hat\alpha_1 T)^{1/3}$. "
             r"``Andrews QS'' uses the quadratic-spectral kernel with "
             r"$M^{\star} = 1.3221 \, (\hat\alpha_2 T)^{1/5}$, computed "
             r"with a manual kernel-consistent HAC sandwich. All three "
             r"columns use canonical $\FTEIRb$ (input $= r_t^2$).}")
    L.append(r"\label{tab:hac_andrews}")
    L.append(r"\footnotesize")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{lccc}")
    L.append(r"\toprule")
    L.append(r"Index & Baseline (Bartlett, lag $=5$) & "
             r"Andrews Bartlett auto & Andrews QS auto \\")
    L.append(r"\midrule")
    for idx in US_INDICES:
        r_base = all_reg[(idx, "baseline")]
        r_bart = all_reg[(idx, "andrews_bartlett")]
        r_qs   = all_reg[(idx, "andrews_qs")]
        M_bart = all_bw[(idx, "bartlett")]["M"]
        M_qs   = all_bw[(idx, "qs")]["M"]
        idx_esc = idx.replace("&", r"\&")
        # Row 1: point estimate + HAC standard error
        L.append(
            f"{idx_esc} & "
            f"${r_base['beta_vix']:+.5f}^{{{stars(r_base['p_vix'])}}}$\\,$({r_base['se_vix']:.5f})$ & "
            f"${r_bart['beta_vix']:+.5f}^{{{stars(r_bart['p_vix'])}}}$\\,$({r_bart['se_vix']:.5f})$ & "
            f"${r_qs['beta_vix']:+.5f}^{{{stars(r_qs['p_vix'])}}}$\\,$({r_qs['se_vix']:.5f})$ \\\\"
        )
        # Row 2: t-statistic + bandwidth
        L.append(
            f" & $[t={r_base['t_vix']:+.2f},\\ M=5]$ & "
            f"$[t={r_bart['t_vix']:+.2f},\\ M^{{\\star}}={M_bart}]$ & "
            f"$[t={r_qs['t_vix']:+.2f},\\ M^{{\\star}}={M_qs}]$ \\\\"
        )
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} Canonical $\FTEIRb$ (input $= r_t^2$), "
             r"$252$-day rolling window with step-size $5$. Andrews (1993) "
             r"plug-in bandwidths are computed from AR(1) fits to the OLS "
             r"``score'' moments $\hat u_t\, x_{t,j}$, aggregated with unit "
             r"weights excluding the intercept, and rounded to the nearest "
             r"integer for the HAC weighting sum. HAC covariance uses a "
             r"kernel-consistent manual sandwich matching each column's "
             r"kernel choice. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    out_path.write_text("\n".join(L), encoding="utf-8")


# -----------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------
def main():
    log_path = LOG_DIR / "run_hac_andrews.log"
    tee = Tee(log_path)
    sys.stdout = tee
    try:
        print("=" * 74)
        print(f"  Andrews (1993) HAC bandwidth (v1.2.HAC)")
        print(f"  Start (UTC): {_utcnow()}")
        print("=" * 74)

        vix = load_vix()
        print(f"[VIX] {len(vix)} obs")

        all_reg = {}
        all_bw  = {}

        for idx, csv_name in US_INDICES.items():
            print(f"\n>>> {idx} ({csv_name})")
            close = load_close(csv_name)
            y, X = build_reg_sample(close, vix)
            T = len(y)
            print(f"    T = {T}  (canonical FTEI-R2 regression sample)")

            # 1. Baseline: Bartlett, lag=5
            r_base = fit_ols_hac(y, X, kernel="bartlett", M=5)
            all_reg[(idx, "baseline")] = r_base
            print(f"    Baseline Bartlett lag=5      "
                  f"beta_vix={r_base['beta_vix']:+.5f}  "
                  f"t={r_base['t_vix']:+.2f}  p={r_base['p_vix']:.2e}")

            # OLS residuals for pilot AR(1)
            beta0 = np.linalg.solve(X.T @ X, X.T @ y)
            u = y - X @ beta0

            # 2. Andrews Bartlett auto
            bw_bart = andrews_bandwidth(X, u, kernel="bartlett")
            all_bw[(idx, "bartlett")] = bw_bart
            r_bart = fit_ols_hac(y, X, kernel="bartlett", M=bw_bart["M"])
            all_reg[(idx, "andrews_bartlett")] = r_bart
            print(f"    Andrews Bartlett auto        "
                  f"beta_vix={r_bart['beta_vix']:+.5f}  "
                  f"t={r_bart['t_vix']:+.2f}  "
                  f"M*={bw_bart['M_star']:.2f} -> M={bw_bart['M']}  "
                  f"(alpha_1={bw_bart['alpha_q']:.3f})")

            # 3. Andrews QS auto
            bw_qs = andrews_bandwidth(X, u, kernel="qs")
            all_bw[(idx, "qs")] = bw_qs
            r_qs = fit_ols_hac(y, X, kernel="qs", M=bw_qs["M"])
            all_reg[(idx, "andrews_qs")] = r_qs
            print(f"    Andrews QS auto              "
                  f"beta_vix={r_qs['beta_vix']:+.5f}  "
                  f"t={r_qs['t_vix']:+.2f}  "
                  f"M*={bw_qs['M_star']:.2f} -> M={bw_qs['M']}  "
                  f"(alpha_2={bw_qs['alpha_q']:.3f})")

        # SAVE
        rows = [{"index": idx, "spec": spec, **r}
                for (idx, spec), r in all_reg.items()]
        pd.DataFrame(rows).to_csv(TAB_DIR / "regression_hac_andrews.csv", index=False)
        print(f"\n  [Saved] tables/regression_hac_andrews.csv")

        latex_hac_andrews(all_reg, all_bw, TAB_DIR / "table_hac_andrews.tex")
        print(f"  [Saved] tables/table_hac_andrews.tex (regenerated with Andrews plug-in bandwidths)")

        canonical = {
            "version": "1.2.HAC",
            "component": "Andrews (1993) automatic HAC bandwidth",
            "executed_by": "CherryClaw",
            "run_at_utc": _utcnow(),
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE,
            "indices": list(US_INDICES.keys()),
            "results":    {f"{idx}||{spec}": r for (idx, spec), r in all_reg.items()},
            "bandwidths": {f"{idx}||{k}":    v for (idx, k), v in all_bw.items()},
        }
        with open(TAB_DIR / "canonical_results_hac_andrews.json", "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, default=str)
        print(f"  [Saved] tables/canonical_results_hac_andrews.json")

        print("\n" + "=" * 74)
        print("  ANDREWS-HAC VERDICT")
        print("=" * 74)
        for idx in US_INDICES:
            for spec, label in [("baseline",         "Baseline Bartlett lag=5"),
                                ("andrews_bartlett", "Andrews Bartlett auto"),
                                ("andrews_qs",       "Andrews QS auto")]:
                r = all_reg[(idx, spec)]
                sign = "NEG" if r["beta_vix"] < 0 else "POS"
                print(f"  {idx:20s} {label:28s} "
                      f"beta={r['beta_vix']:+.5f}  t={r['t_vix']:+.2f}  "
                      f"{sign} {stars(r['p_vix'])}")
        print(f"\n  Done at (UTC): {_utcnow()}")
        print("=" * 74)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
