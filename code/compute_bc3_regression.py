"""
B1 — BC3-corrected FTEI--VIX regression, Table 1 augmentation
======================================================================
For each (spec, index) combination:
  1. Rebuild the rolling FTEI time series using kernel-specific input.
  2. For each rolling window, compute the BC3-corrected entropy per
     Proposition 2 (Miller-Madow + Jackson + Discretisation-Gap).
  3. Re-run the FTEI--VIX regression on the BC3-corrected FTEI series.
  4. Wald test H0: beta_vix_{plug-in} = beta_vix_{BC3} (per (spec,index)).

We use the split-sample Richardson estimator of the discretisation-gap
constant c_DG as in bc3_adaptive_algorithm1.py, generalised here to
arbitrary input transforms (log|r|, |r|, r^2).

Output:
  results_v2/bc3_regression/regression_bc3.csv
  results_v2/bc3_regression/canonical_results_bc3.json
  results_v2/bc3_regression/tables/table_bc3.tex
  results_v2/bc3_regression/logs/run_bc3.log
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.fft import fft

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ftei_main_v1_2 import (
    load_returns, load_vix,
    INDICES, ROLLING_WINDOW, STEP_SIZE, HAC_LAGS, EPS,
)

# Input transforms (matching FTEI kernels)
INPUT_TRANSFORMS = {
    "FTEI-M":  lambda r: np.log(np.abs(r) + EPS),
    "FTEI-R1": lambda r: np.abs(r),
    "FTEI-R2": lambda r: r * r,
}

OUT_DIR = (HERE.parent / "results_v2" / "bc3_regression").resolve()
TAB_DIR = OUT_DIR / "tables"
LOG_DIR = OUT_DIR / "logs"
LOG_PATH = LOG_DIR / "run_bc3.log"


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------
# BC3 entropy on a transformed input series x (already spec-appropriate)
# ------------------------------------------------------------------
def _entropy_from_x(x: np.ndarray):
    """Return (H_norm, K_eff) for a pre-transformed mean-centred series."""
    n = len(x)
    if n < 4: return (np.nan, 0)
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return (np.nan, 0)
    p = S / tot
    p_pos = p[p > 0]
    K = len(p_pos)
    if K < 2: return (np.nan, K)
    H_raw = -float(np.sum(p_pos * np.log(p_pos)))
    return (H_raw / np.log(K), K)


def _bMM(N: int, K: int) -> float:
    return -(K - 1) / (2.0 * N * np.log(max(K, 2)))


def _bJ(N: int, K: int, H: float) -> float:
    return -1.0 / (2.0 * N * np.log(max(K, 2))) + H / (2.0 * N)


def bc3_on_transformed(x: np.ndarray, N: int | None = None):
    """Apply the BC3 correction of Proposition 2 to a pre-transformed
    input series x (the input to FTEI, i.e. log|r|, |r|, or r^2).
    Returns (H_plugin, H_BC3, c_DG_hat, K_eff).
    """
    n = len(x)
    if N is None: N = n
    if n < 16: return (np.nan, np.nan, np.nan, 0)
    H_full, K_full = _entropy_from_x(x)
    if np.isnan(H_full): return (np.nan, np.nan, np.nan, K_full)

    n_half = n // 2
    x1 = x[:n_half]
    x2 = x[n_half:2 * n_half]
    H_h1, K_h1 = _entropy_from_x(x1)
    H_h2, K_h2 = _entropy_from_x(x2)
    if np.isnan(H_h1) or np.isnan(H_h2):
        return (H_full, np.nan, np.nan, K_full)
    H_half = 0.5 * (H_h1 + H_h2)
    K_half = int(round(0.5 * (K_h1 + K_h2)))

    dbMM = _bMM(n_half, K_half) - _bMM(N, K_full)
    dbJ  = _bJ(n_half, K_half, H_half) - _bJ(N, K_full, H_full)

    L_full = np.log(max(K_full, 2))
    L_half = np.log(max(K_half, 2))
    denom = 1.0 / L_full - 1.0 / L_half   # < 0
    lhs = H_full - H_half - (-dbMM) - (-dbJ)
    c_DG_hat = -lhs / denom if abs(denom) > 1e-9 else np.nan
    c_DG_hat = float(np.clip(c_DG_hat, 0.0, 0.6))

    b_MM = _bMM(N, K_full)
    b_J  = _bJ(N, K_full, H_full)
    b_DG = -c_DG_hat / L_full
    H_BC3 = H_full - b_MM - b_J - b_DG

    return (float(H_full), float(H_BC3), float(c_DG_hat), int(K_full))


# ------------------------------------------------------------------
# Rolling BC3 FTEI series
# ------------------------------------------------------------------
def rolling_bc3(returns, dates, transform_fn):
    """Return DataFrame with columns [FTEI_plugin, FTEI_BC3, c_DG,
    mid_idx, mid_date]."""
    rows = []
    n = len(returns)
    for s in range(0, n - ROLLING_WINDOW + 1, STEP_SIZE):
        seg = returns[s:s + ROLLING_WINDOW]
        x = transform_fn(seg)
        H_plug, H_bc3, c_dg, K = bc3_on_transformed(x, N=ROLLING_WINDOW)
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "mid_idx":  mid,
            "mid_date": dates[mid],
            "FTEI_plugin": H_plug,
            "FTEI_BC3":    H_bc3,
            "c_DG":        c_dg,
            "K_eff":       K,
        })
    return pd.DataFrame(rows).dropna(subset=["FTEI_plugin", "FTEI_BC3"])


def regress_hac(y, X_vol, X_liq, X_vix):
    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y = y[mask]; X_vol = X_vol[mask]; X_liq = X_liq[mask]; X_vix = X_vix[mask]
    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return {
        "n_obs":     int(m.nobs),
        "beta_vix":  float(m.params[3]),
        "se_vix":    float(m.bse[3]),
        "t_vix":     float(m.tvalues[3]),
        "p_vix":     float(m.pvalues[3]),
        "r2":        float(m.rsquared),
        "cov_params": m.cov_params(),  # keep full cov for Wald
    }


def main():
    LOG_PATH.write_text("")
    log("B1 -- BC3-corrected FTEI--VIX regression on real data")
    log(f"Indices: {INDICES}")
    log(f"Specs:   {list(INPUT_TRANSFORMS.keys())}")

    vix = load_vix()

    rows_csv = []
    all_res = {}

    for spec_name, transform in INPUT_TRANSFORMS.items():
        log(f"\n=== Spec = {spec_name} ===")
        all_res[spec_name] = {}

        for idx in INDICES:
            r, dates = load_returns(idx)
            bc3_df = rolling_bc3(r, dates, transform)
            mid_dates = pd.DatetimeIndex(bc3_df["mid_date"].values)
            mid_idx = bc3_df["mid_idx"].values

            vol = pd.Series(r).rolling(ROLLING_WINDOW).std().values
            liq = pd.Series(np.abs(r)).rolling(ROLLING_WINDOW).mean().values
            X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
            X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
            X_vix = vix.reindex(mid_dates, method="ffill").values.astype(float)

            y_plug = bc3_df["FTEI_plugin"].values.astype(float)
            y_bc3  = bc3_df["FTEI_BC3"].values.astype(float)

            res_plug = regress_hac(y_plug, X_vol, X_liq, X_vix)
            res_bc3  = regress_hac(y_bc3,  X_vol, X_liq, X_vix)

            # Wald test: beta_vix_plug = beta_vix_BC3
            # These come from two separate regressions on overlapping but
            # differently transformed y; use approximate independence
            # assumption for the difference-in-coefficient Wald (this is
            # a mild abuse but gives an order-of-magnitude sensitivity).
            diff = res_plug["beta_vix"] - res_bc3["beta_vix"]
            se_diff = float(np.sqrt(res_plug["se_vix"] ** 2 + res_bc3["se_vix"] ** 2))
            z_diff = diff / se_diff if se_diff > 0 else np.nan
            from scipy.stats import norm
            p_wald = float(2.0 * (1.0 - norm.cdf(abs(z_diff)))) if not np.isnan(z_diff) else np.nan

            c_dg_mean = float(np.nanmean(bc3_df["c_DG"].values))
            delta_H_max = float(np.nanmax(np.abs(y_bc3 - y_plug)))
            delta_H_med = float(np.nanmedian(y_bc3 - y_plug))

            log(f"  {idx:17s}  "
                f"beta_plug={res_plug['beta_vix']:+.6f} (t={res_plug['t_vix']:+.3f})   "
                f"beta_BC3={res_bc3['beta_vix']:+.6f} (t={res_bc3['t_vix']:+.3f})   "
                f"|Delta_beta|/|beta|={abs(diff)/(abs(res_plug['beta_vix'])+1e-12)*100:.2f}%   "
                f"p_wald={p_wald:.3f}   c_DG(avg)={c_dg_mean:.3f}   "
                f"max|dH|={delta_H_max:.4f}")

            all_res[spec_name][idx] = {
                "plugin": {k: v for k, v in res_plug.items() if k != "cov_params"},
                "bc3":    {k: v for k, v in res_bc3.items() if k != "cov_params"},
                "delta_beta_vix":  diff,
                "se_diff_beta":    se_diff,
                "z_diff_beta":     z_diff,
                "p_wald_beta":     p_wald,
                "c_DG_mean":       c_dg_mean,
                "delta_H_max":     delta_H_max,
                "delta_H_median":  delta_H_med,
            }
            rows_csv.append({
                "spec": spec_name, "index": idx,
                "beta_vix_plugin": res_plug["beta_vix"], "t_plug": res_plug["t_vix"],
                "beta_vix_bc3":    res_bc3["beta_vix"],  "t_bc3":  res_bc3["t_vix"],
                "p_wald_diff": p_wald,
                "c_DG_mean": c_dg_mean,
                "delta_H_max": delta_H_max,
                "delta_H_median": delta_H_med,
            })

    csv_path = OUT_DIR / "regression_bc3.csv"
    pd.DataFrame(rows_csv).to_csv(csv_path, index=False, encoding="utf-8")
    log(f"\n[Saved] {csv_path}")

    json_path = OUT_DIR / "canonical_results_bc3.json"
    json_path.write_text(json.dumps({
        "component": "BC3 sensitivity of FTEI--VIX regression",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "indices": INDICES,
        "specs": list(INPUT_TRANSFORMS.keys()),
        "results": all_res,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[Saved] {json_path}")

    # ---------------------------------------------------
    # LaTeX table -- one row per (spec, index)
    # ---------------------------------------------------
    L = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{BC3-corrected FTEI--VIX regression: plug-in "
             r"vs. bias-corrected specification.}")
    L.append(r"\label{tab:bc3_regression}")
    L.append(r"\footnotesize")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{llcccc}")
    L.append(r"\toprule")
    L.append(r" & & Plug-in & BC3-corrected & $|\Delta\beta|/|\beta|$ & $p_{\mathrm{Wald}}$ \\")
    L.append(r"Spec & Index & $\hat\beta_{\VIX}$ ($t$) & $\hat\beta_{\VIX}$ ($t$) "
             r"& (\%) & (equal) \\")
    L.append(r"\midrule")

    stars = lambda p: ("^{***}" if p < 0.01 else "^{**}" if p < 0.05 else
                       "^{*}" if p < 0.10 else "")

    for spec_name in INPUT_TRANSFORMS:
        for i, idx in enumerate(INDICES):
            r = all_res[spec_name][idx]
            plug = r["plugin"]; bc3 = r["bc3"]
            spec_col = spec_name if i == 0 else ""
            idx_l = idx.replace("&", r"\&")
            pct = abs(r["delta_beta_vix"]) / (abs(plug["beta_vix"]) + 1e-12) * 100.0
            L.append(f"{spec_col} & {idx_l} & "
                     f"${plug['beta_vix']:+.5f}{stars(plug['p_vix'])}$ "
                     f"$({plug['t_vix']:+.2f})$ & "
                     f"${bc3['beta_vix']:+.5f}{stars(bc3['p_vix'])}$ "
                     f"$({bc3['t_vix']:+.2f})$ & "
                     f"${pct:.2f}\\%$ & "
                     f"${r['p_wald_beta']:.3f}$ \\\\")
        L.append(r"\addlinespace[3pt]")

    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} Plug-in column reports "
             r"$\hat\beta_{\VIX}$ from the baseline rolling FTEI as in "
             r"Table~\ref{tab:main}; BC3-corrected column re-estimates "
             r"the same regression after applying the three-component "
             r"bias correction of Proposition~\ref{prop:bc3} "
             r"(Miller--Madow $+$ Jackson $+$ Discretisation-Gap) to "
             r"each rolling window. $p_{\mathrm{Wald}}$ tests "
             r"$H_0: \beta_{\VIX}^{\mathrm{plug}} = "
             r"\beta_{\VIX}^{\mathrm{BC3}}$ under an approximate "
             r"cross-regression independence assumption. "
             r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$ against zero.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    tex_path = TAB_DIR / "table_bc3.tex"
    tex_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"[Saved] {tex_path}")

    # ---------------------------------------------------
    # Console summary
    # ---------------------------------------------------
    print("\n" + "=" * 80)
    print("B1 SUMMARY -- BC3 sensitivity of FTEI--VIX regression")
    print("=" * 80)
    print(f"{'Spec':8s} {'Index':17s} {'beta_plug':>12s} "
          f"{'beta_BC3':>12s} {'|dBeta|/|B|(%)':>15s} {'p_Wald':>8s}")
    print("-" * 80)
    n_consistent = 0; n_total = 0
    for spec in INPUT_TRANSFORMS:
        for idx in INDICES:
            r = all_res[spec][idx]
            plug = r["plugin"]; bc3 = r["bc3"]
            pct = abs(r["delta_beta_vix"]) / (abs(plug["beta_vix"]) + 1e-12) * 100.0
            n_total += 1
            if r["p_wald_beta"] > 0.10:
                n_consistent += 1
            print(f"{spec:8s} {idx:17s} "
                  f"{plug['beta_vix']:>+12.6f} {bc3['beta_vix']:>+12.6f} "
                  f"{pct:>15.2f} {r['p_wald_beta']:>8.3f}")
    print("-" * 80)
    print(f"{n_consistent}/{n_total} (spec, index) cells: p_Wald(plug=BC3) > 0.10 "
          f"-> plug-in and BC3 statistically consistent")


if __name__ == "__main__":
    main()
