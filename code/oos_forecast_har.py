"""
oos_forecast_har.py — Out-of-sample forecast evaluation (Sprint 2A / B1)
=====================================================================

Compares two nested predictors of the next-21-day log realised volatility
on the S&P 500, NASDAQ, and Dow Jones (2000-2024):

  M0  Baseline HAR-RV (Corsi 2009)
        log RV_{t+1:t+21} = b0 + b_d * log RV^{(d)}_t
                              + b_w * log RV^{(w)}_t
                              + b_m * log RV^{(m)}_t + eps
  M1  HAR-RV + FTEI-M
        Same as M0 plus g * FTEI-M_t (contemporaneous, no look-ahead:
        FTEI-M_t uses log|r_{t-251:t}| only).

Recursive expanding-window scheme with quarterly re-estimation.
Metrics: out-of-sample R^2 (Campbell-Thompson 2008), MSFE ratio,
Diebold-Mariano (1995) test with HLN small-sample correction,
Clark-West (2007) test for nested models (recommended for M1 vs M0).

Output:
  results_v2/oos/oos_forecast_summary.json
  results_v2/oos/tables/table_oos.tex
  results_v2/oos/figures/oos_forecast_paths.png       (optional)

Author  : CherryClaw (Claude Opus 4.7), 2026-07-20
"""
from __future__ import annotations

import sys
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ftei_main_v1_2 import (  # noqa: E402
    DATA_DIR, ROLLING_WINDOW, EPS, INDICES, load_returns, ftei_M,
)

OUT_DIR = (HERE.parent / "results_v2" / "oos").resolve()
(OUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "run.log"


def log(msg: str) -> None:
    line = f"[{datetime.utcnow().isoformat(timespec='seconds')}Z] {msg}"
    print(line)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ─────────────────────────────────────────────────────────────────
# Data prep
# ─────────────────────────────────────────────────────────────────
def build_har_panel(returns: np.ndarray, dates: pd.DatetimeIndex,
                    horizon: int = 21) -> pd.DataFrame:
    """
    Build the HAR predictor panel + target.

    For each t we form:
      RV_daily    = |r_t|                   (daily realised variance proxy)
      RV_weekly   = mean_{s in t-4..t}(r_s^2)^{1/2}
      RV_monthly  = mean_{s in t-20..t}(r_s^2)^{1/2}
      target y_t  = log( sqrt( sum_{s=t+1..t+21} r_s^2 ) )   (21-day RV)

    We use squared returns (not high-freq) as the RV proxy (paper limitation
    already declared; consistent with the FTEI construction).
    """
    r = pd.Series(returns, index=dates, name="r")
    r2 = r ** 2

    # daily / weekly / monthly RV proxies (in-sample, using info up to t)
    rv_d = np.sqrt(r2)
    rv_w = np.sqrt(r2.rolling(5).mean())
    rv_m = np.sqrt(r2.rolling(22).mean())

    log_rv_d = np.log(rv_d + EPS)
    log_rv_w = np.log(rv_w + EPS)
    log_rv_m = np.log(rv_m + EPS)

    # target: forward 21-day RV
    fwd = np.sqrt(r2.rolling(horizon).sum().shift(-horizon))
    y = np.log(fwd + EPS)

    df = pd.concat([y.rename("y"),
                    log_rv_d.rename("log_rv_d"),
                    log_rv_w.rename("log_rv_w"),
                    log_rv_m.rename("log_rv_m")], axis=1)
    return df


def rolling_ftei_series(returns: np.ndarray,
                        dates: pd.DatetimeIndex) -> pd.Series:
    """FTEI-M at each date t, using [t-251, t] (no look-ahead)."""
    n = len(returns)
    out = np.full(n, np.nan)
    for t in range(ROLLING_WINDOW - 1, n):
        seg = returns[t - ROLLING_WINDOW + 1: t + 1]
        val, _, _ = ftei_M(seg)
        out[t] = val
    return pd.Series(out, index=dates, name="FTEI_M")


# ─────────────────────────────────────────────────────────────────
# Forecast engine
# ─────────────────────────────────────────────────────────────────
def recursive_forecast(df: pd.DataFrame, insample_end: str = "2010-12-31",
                       refit_every: int = 63) -> pd.DataFrame:
    """
    Expanding-window recursive forecast with quarterly (63-day) re-estimation.
    Two models: M0 (HAR) and M1 (HAR + FTEI).
    Returns df with columns: y_true, y_hat_M0, y_hat_M1, in_sample.
    """
    dfx = df.dropna().copy()
    dates = dfx.index
    n = len(dfx)

    # locate the earliest OOS index
    split_idx = int(np.searchsorted(dates, pd.Timestamp(insample_end)))
    if split_idx >= n:
        raise RuntimeError("OOS split beyond sample end.")
    log(f"    n_total={n}, split at {dates[split_idx].date()} "
        f"(idx={split_idx}), OOS length = {n - split_idx}")

    y_true = dfx["y"].values
    yhat_M0 = np.full(n, np.nan)
    yhat_M1 = np.full(n, np.nan)

    # feature matrices
    X0_cols = ["log_rv_d", "log_rv_w", "log_rv_m"]
    X1_cols = X0_cols + ["FTEI_M"]

    beta0, beta1 = None, None
    for t in range(split_idx, n):
        # re-estimate at split or every refit_every steps
        if (t - split_idx) % refit_every == 0:
            train = dfx.iloc[:t]
            y_tr = train["y"].values
            X0_tr = sm.add_constant(train[X0_cols].values)
            X1_tr = sm.add_constant(train[X1_cols].values)
            m0 = sm.OLS(y_tr, X0_tr).fit()
            m1 = sm.OLS(y_tr, X1_tr).fit()
            beta0, beta1 = m0.params, m1.params

        x0 = np.concatenate([[1.0], dfx.iloc[t][X0_cols].values])
        x1 = np.concatenate([[1.0], dfx.iloc[t][X1_cols].values])
        yhat_M0[t] = float(x0 @ beta0)
        yhat_M1[t] = float(x1 @ beta1)

    out = pd.DataFrame({
        "y_true":  y_true,
        "y_hat_M0": yhat_M0,
        "y_hat_M1": yhat_M1,
        "in_sample": np.arange(n) < split_idx,
    }, index=dates)
    return out


# ─────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────
def dm_test(e1: np.ndarray, e2: np.ndarray, h: int = 21):
    """
    Diebold-Mariano (1995) test with Harvey-Leybourne-Newbold (1997)
    small-sample correction.
      H_0: MSFE(M1) = MSFE(M2), two-sided.
    e1, e2 are the two error series (same length).
    """
    d = e1 ** 2 - e2 ** 2
    T = len(d)
    d_bar = d.mean()
    # NW variance with h-1 lags (max lag for h-step forecast)
    max_lag = max(1, h - 1)
    gamma0 = np.var(d, ddof=0)
    var_d = gamma0
    for k in range(1, max_lag + 1):
        cov_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        var_d += 2.0 * (1.0 - k / (max_lag + 1)) * cov_k
    if var_d <= 0:
        return {"dm_stat": np.nan, "p_value": np.nan, "corrected": False}
    dm = d_bar / np.sqrt(var_d / T)
    # HLN correction
    hln_factor = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_hln = dm * hln_factor
    from scipy.stats import t as tdist
    p = 2.0 * (1.0 - tdist.cdf(abs(dm_hln), df=T - 1))
    return {"dm_stat": float(dm), "dm_hln": float(dm_hln),
            "p_value": float(p), "T": int(T)}


def cw_test(y: np.ndarray, yhat_bench: np.ndarray, yhat_alt: np.ndarray,
            h: int = 21):
    """
    Clark-West (2007) test for nested predictive-ability comparison.
      f_t = (y - yhat_bench)^2 - [(y - yhat_alt)^2 - (yhat_bench - yhat_alt)^2]
    Then a t-test that mean(f) > 0 (one-sided).
    """
    e_b = y - yhat_bench
    e_a = y - yhat_alt
    adj = (yhat_bench - yhat_alt) ** 2
    f = e_b ** 2 - (e_a ** 2 - adj)
    T = len(f)
    f_bar = f.mean()
    max_lag = max(1, h - 1)
    gamma0 = np.var(f, ddof=0)
    var_f = gamma0
    for k in range(1, max_lag + 1):
        cov_k = np.mean((f[k:] - f_bar) * (f[:-k] - f_bar))
        var_f += 2.0 * (1.0 - k / (max_lag + 1)) * cov_k
    if var_f <= 0:
        return {"cw_stat": np.nan, "p_value": np.nan}
    cw = f_bar / np.sqrt(var_f / T)
    from scipy.stats import norm
    p = 1.0 - norm.cdf(cw)  # one-sided: alt is better
    return {"cw_stat": float(cw), "p_value_one_sided": float(p), "T": int(T)}


def evaluate(forecast_df: pd.DataFrame) -> dict:
    """Compute OOS R^2, MSFE, DM & CW tests on the OOS block."""
    oos = forecast_df[~forecast_df["in_sample"]].dropna()
    y = oos["y_true"].values
    yh0 = oos["y_hat_M0"].values
    yh1 = oos["y_hat_M1"].values

    e0 = y - yh0
    e1 = y - yh1
    msfe0 = float(np.mean(e0 ** 2))
    msfe1 = float(np.mean(e1 ** 2))
    r2_oos_M0 = 1.0 - msfe0 / float(np.var(y, ddof=0))
    r2_oos_M1 = 1.0 - msfe1 / float(np.var(y, ddof=0))
    r2_delta_M1_vs_M0 = 1.0 - msfe1 / msfe0

    dm = dm_test(e0, e1, h=21)
    cw = cw_test(y, yh0, yh1, h=21)

    return {
        "n_oos": int(len(oos)),
        "MSFE_M0_HAR":         msfe0,
        "MSFE_M1_HAR_plus_FTEI": msfe1,
        "OOS_R2_M0":           float(r2_oos_M0),
        "OOS_R2_M1":           float(r2_oos_M1),
        "OOS_R2_CT_M1_vs_M0":  float(r2_delta_M1_vs_M0),
        "MSFE_ratio":          float(msfe1 / msfe0),
        "DM_test":             dm,
        "CW_test":             cw,
    }


# ─────────────────────────────────────────────────────────────────
# LaTeX table
# ─────────────────────────────────────────────────────────────────
def _star(p, one_sided=False):
    if p < 0.001: return "$^{***}$"
    if p < 0.01:  return "$^{**}$"
    if p < 0.05:  return "$^{*}$"
    return ""


def emit_oos_table(all_results: dict, path: Path):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Out-of-sample forecast comparison: HAR-RV "
                 r"\citep{Corsi2009} versus HAR-RV augmented with "
                 r"$\FTEIM_t$. Target: log 21-day realised volatility. "
                 r"Recursive expanding-window scheme with quarterly "
                 r"re-estimation. In-sample: 2000--2010; OOS: 2011--2024. "
                 r"Diebold--Mariano test uses Harvey--Leybourne--Newbold "
                 r"small-sample correction. Clark--West test is the "
                 r"nested-model one-sided variant.}")
    lines.append(r"\label{tab:oos}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\hline\hline")
    lines.append(r"Metric & S\&P 500 & NASDAQ & Dow Jones \\")
    lines.append(r"\hline")

    def row(label, key, fmt="{:.4f}"):
        cells = [fmt.format(all_results[idx][key]) for idx in INDICES]
        return f"{label} & " + " & ".join(cells) + r" \\"

    lines.append(row(r"OOS $R^2$, HAR-RV (M0)",              "OOS_R2_M0"))
    lines.append(row(r"OOS $R^2$, HAR-RV$+\FTEIM$ (M1)",     "OOS_R2_M1"))
    lines.append(row(r"Campbell--Thompson $\Delta R^2$",     "OOS_R2_CT_M1_vs_M0"))
    lines.append(row(r"MSFE ratio (M1/M0)",                  "MSFE_ratio"))
    lines.append(r"\hline")

    dm_cells = []
    for idx in INDICES:
        r = all_results[idx]["DM_test"]
        dm_cells.append(f"{r['dm_hln']:.2f}{_star(r['p_value'])}")
    lines.append(r"DM (HLN)$^{\dagger}$        & " + " & ".join(dm_cells) + r" \\")

    cw_cells = []
    for idx in INDICES:
        r = all_results[idx]["CW_test"]
        cw_cells.append(f"{r['cw_stat']:.2f}{_star(r['p_value_one_sided'])}")
    lines.append(r"Clark--West                  & " + " & ".join(cw_cells) + r" \\")

    n_cells = [str(all_results[idx]["n_oos"]) for idx in INDICES]
    lines.append(r"$n_{\text{OOS}}$            & " + " & ".join(n_cells) + r" \\")

    lines.append(r"\hline\hline")
    lines.append(r"\multicolumn{4}{l}{\footnotesize $^{*}p<0.05$, "
                 r"$^{**}p<0.01$, $^{***}p<0.001$. "
                 r"$\dagger$: DM two-sided; CW one-sided (alt$>$bench).}")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main():
    if LOG_PATH.exists(): LOG_PATH.unlink()
    log("=" * 60)
    log("Sprint 2A / B1: OOS Forecast HAR-RV vs HAR-RV+FTEI-M")
    log("=" * 60)

    all_results = {}
    for idx_name in INDICES:
        log(f"\n>>> {idx_name}")
        rets, dates = load_returns(idx_name)
        log(f"    returns: {len(rets)} obs")

        panel = build_har_panel(rets, dates, horizon=21)
        ftei = rolling_ftei_series(rets, dates)
        panel = panel.join(ftei)

        fc = recursive_forecast(panel, insample_end="2010-12-31",
                                refit_every=63)
        res = evaluate(fc)
        all_results[idx_name] = res

        log(f"    OOS R^2 HAR-RV     : {res['OOS_R2_M0']:.4f}")
        log(f"    OOS R^2 HAR+FTEI-M : {res['OOS_R2_M1']:.4f}")
        log(f"    CT delta R^2       : {res['OOS_R2_CT_M1_vs_M0']:+.4f}")
        log(f"    MSFE ratio         : {res['MSFE_ratio']:.4f}")
        log(f"    DM(HLN) stat/p     : {res['DM_test']['dm_hln']:.3f} / "
            f"{res['DM_test']['p_value']:.4f}")
        log(f"    CW stat/p(one)     : {res['CW_test']['cw_stat']:.3f} / "
            f"{res['CW_test']['p_value_one_sided']:.4f}")

    emit_oos_table(all_results, OUT_DIR / "tables" / "table_oos.tex")
    log(f"\n[OK] LaTeX table → {OUT_DIR/'tables/table_oos.tex'}")

    summary = {
        "utc_completed": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "in_sample_end": "2010-12-31",
        "forecast_horizon_days": 21,
        "refit_freq_days": 63,
        "results": all_results,
    }
    (OUT_DIR / "oos_forecast_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log(f"[OK] Summary → {OUT_DIR/'oos_forecast_summary.json'}")


if __name__ == "__main__":
    main()
