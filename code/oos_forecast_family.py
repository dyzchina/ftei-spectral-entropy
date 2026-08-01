"""
oos_forecast_family.py
======================
Sprint 3 / Day 3 PM — HAR-RV out-of-sample forecast evaluation for all
three FTEI specifications (FTEI-R2 canonical, FTEI-M, FTEI-R1).

Extends oos_forecast_har.py (which hard-codes FTEI-M) by looping over
the three FTEI kernels. Reuses the same forecast engine
(recursive expanding-window, quarterly re-estimation, in-sample ends
2010-12-31) and the same diagnostics (Campbell-Thompson OOS R^2,
Diebold-Mariano with HLN correction, Clark-West nested-model test).

Emits:
    submission/results_v2/oos/tables/table_oos.tex   (3-spec version)
    submission/results_v2/oos/oos_forecast_family_summary.json
"""
from __future__ import annotations
import sys
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Tuple, Callable
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ftei_main_v1_2 import (  # noqa: E402
    DATA_DIR, ROLLING_WINDOW, EPS, INDICES, load_returns,
    ftei_M, ftei_R1, ftei_R2,
)
from oos_forecast_har import build_har_panel  # noqa: E402

OUT_DIR = (HERE.parent / "results_v2" / "oos").resolve()
(OUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "family_run.log"

SPECS: dict[str, Callable] = {
    "FTEI-R2": ftei_R2,
    "FTEI-M":  ftei_M,
    "FTEI-R1": ftei_R1,
}
SPEC_LATEX = {
    "FTEI-R2": r"$\FTEIRb$ (canonical)",
    "FTEI-M":  r"$\FTEIM$ (robustness)",
    "FTEI-R1": r"$\FTEIRa$ (robustness)",
}


def log(msg: str) -> None:
    line = f"[{datetime.utcnow().isoformat(timespec='seconds')}Z] {msg}"
    print(line)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def rolling_ftei_series_generic(returns: np.ndarray,
                                dates: pd.DatetimeIndex,
                                kernel: Callable,
                                name: str = "FTEI") -> pd.Series:
    """Compute FTEI at each date t using [t-251, t] (no look-ahead)."""
    n = len(returns)
    out = np.full(n, np.nan)
    for t in range(ROLLING_WINDOW - 1, n):
        seg = returns[t - ROLLING_WINDOW + 1: t + 1]
        val = kernel(seg)
        # kernel returns either a scalar or a tuple (H_norm, ...)
        if isinstance(val, tuple):
            val = val[0]
        out[t] = val
    return pd.Series(out, index=dates, name=name)


def recursive_forecast_generic(df: pd.DataFrame,
                               ftei_col: str,
                               insample_end: str = "2010-12-31",
                               refit_every: int = 63) -> pd.DataFrame:
    """Expanding-window recursive forecast. M0 = HAR; M1 = HAR + ftei_col."""
    dfx = df.dropna().copy()
    dates = dfx.index
    n = len(dfx)
    split_idx = int(np.searchsorted(dates, pd.Timestamp(insample_end)))
    if split_idx >= n:
        raise RuntimeError("OOS split beyond sample end.")

    y_true = dfx["y"].values
    yhat_M0 = np.full(n, np.nan)
    yhat_M1 = np.full(n, np.nan)
    X0_cols = ["log_rv_d", "log_rv_w", "log_rv_m"]
    X1_cols = X0_cols + [ftei_col]
    beta0, beta1 = None, None
    for t in range(split_idx, n):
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
    return pd.DataFrame({
        "y_true":  y_true,
        "y_hat_M0": yhat_M0,
        "y_hat_M1": yhat_M1,
        "in_sample": np.arange(n) < split_idx,
    }, index=dates)


def evaluate(fc: pd.DataFrame) -> dict:
    oos = fc[~fc["in_sample"]].dropna()
    y = oos["y_true"].values
    m0 = oos["y_hat_M0"].values
    m1 = oos["y_hat_M1"].values
    e0 = y - m0
    e1 = y - m1
    mse0 = float(np.mean(e0 ** 2))
    mse1 = float(np.mean(e1 ** 2))
    # Campbell-Thompson OOS R^2 (relative to mean forecast)
    ybar = np.mean(y)
    ss_tot = float(np.sum((y - ybar) ** 2))
    r2_M0 = 1 - float(np.sum(e0 ** 2)) / ss_tot
    r2_M1 = 1 - float(np.sum(e1 ** 2)) / ss_tot
    r2_CT = r2_M1 - r2_M0
    mse_ratio = mse1 / mse0
    # Diebold-Mariano with HAC(21) — HLN small-sample correction
    d = e0 ** 2 - e1 ** 2
    reg = sm.OLS(d, np.ones(len(d))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 21}
    )
    dm = float(reg.params[0] / reg.bse[0])
    # HLN correction factor
    T = len(d)
    h = 21
    hln_factor = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_hln = dm * hln_factor
    from scipy.stats import t as tdist, norm
    p_dm = 2 * (1 - tdist.cdf(abs(dm_hln), df=T - 1))
    # Clark-West
    cw_series = d + (e0 - e1) ** 2
    cw_reg = sm.OLS(cw_series, np.ones(len(cw_series))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 21}
    )
    cw = float(cw_reg.params[0] / cw_reg.bse[0])
    p_cw = 1 - norm.cdf(cw)
    return dict(
        OOS_R2_M0=r2_M0, OOS_R2_M1=r2_M1,
        OOS_R2_CT_M1_vs_M0=r2_CT, MSFE_ratio=mse_ratio,
        DM_test=dict(dm_hln=dm_hln, p_value=p_dm),
        CW_test=dict(cw_stat=cw, p_value_one_sided=p_cw),
        n_oos=int(len(y)),
    )


def _star(p: float) -> str:
    if p < 0.001: return "$^{***}$"
    if p < 0.01:  return "$^{**}$"
    if p < 0.05:  return "$^{*}$"
    return ""


def emit_oos_table_family(all_results: dict, path: Path) -> None:
    """3-spec version: rows organised as (metric × spec), columns = index."""
    L = []
    L.append(r"\begin{table}[htbp]")
    L.append(r"\centering")
    L.append(r"\caption{Out-of-sample forecast comparison: standard HAR-RV "
             r"\citep{Corsi2009} versus HAR-RV augmented with a member of "
             r"the FTEI family. Target: log 21-day forward realised "
             r"volatility. Recursive expanding-window scheme with "
             r"quarterly re-estimation; in-sample $2000$--$2010$, "
             r"out-of-sample $2011$--$2024$. The Diebold--Mariano test uses "
             r"the Harvey--Leybourne--Newbold small-sample correction; "
             r"Clark--West is the one-sided nested-model variant.}")
    L.append(r"\label{tab:oos}")
    L.append(r"\begin{tabular}{lccc}")
    L.append(r"\hline\hline")
    L.append(r"Metric & S\&P 500 & NASDAQ & Dow Jones \\")
    L.append(r"\hline")

    # Baseline (spec-independent)
    m0_row = all_results["FTEI-R2"]  # same M0 for all specs
    L.append(f"OOS $R^2$, HAR-RV (M0, baseline) & "
             + " & ".join(f"{m0_row[idx]['OOS_R2_M0']:.4f}" for idx in INDICES)
             + r" \\")

    for panel_letter, spec in zip("ABC", ["FTEI-R2", "FTEI-M", "FTEI-R1"]):
        L.append(r"\hline")
        L.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{Panel {panel_letter}: "
                 f"M1 = HAR-RV augmented with {SPEC_LATEX[spec]}}}}} \\\\")
        L.append(r"\hline")
        L.append(r"OOS $R^2$, HAR-RV$+$FTEI (M1) & "
                 + " & ".join(f"{all_results[spec][idx]['OOS_R2_M1']:.4f}" for idx in INDICES)
                 + r" \\")
        L.append(r"Campbell--Thompson $\Delta R^2$ & "
                 + " & ".join(f"{all_results[spec][idx]['OOS_R2_CT_M1_vs_M0']:+.4f}" for idx in INDICES)
                 + r" \\")
        L.append(r"MSFE ratio (M1$/$M0) & "
                 + " & ".join(f"{all_results[spec][idx]['MSFE_ratio']:.4f}" for idx in INDICES)
                 + r" \\")
        dm_cells = [
            f"{all_results[spec][idx]['DM_test']['dm_hln']:+.2f}"
            f"{_star(all_results[spec][idx]['DM_test']['p_value'])}"
            for idx in INDICES
        ]
        L.append(r"DM (HLN)$^{\dagger}$ & " + " & ".join(dm_cells) + r" \\")
        cw_cells = [
            f"{all_results[spec][idx]['CW_test']['cw_stat']:+.2f}"
            f"{_star(all_results[spec][idx]['CW_test']['p_value_one_sided'])}"
            for idx in INDICES
        ]
        L.append(r"Clark--West & " + " & ".join(cw_cells) + r" \\")

    L.append(r"\hline")
    L.append(r"$n_{\text{OOS}}$ & "
             + " & ".join(str(all_results["FTEI-R2"][idx]['n_oos']) for idx in INDICES)
             + r" \\")
    L.append(r"\hline\hline")
    L.append(r"\multicolumn{4}{l}{\footnotesize $^{*}p<0.05$, "
             r"$^{**}p<0.01$, $^{***}p<0.001$. "
             r"$\dagger$: DM two-sided; CW one-sided ($\text{alt}>\text{bench}$).}")
    L.append(r"\end{tabular}")
    L.append(r"\end{table}")
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    log("=" * 68)
    log("Sprint 3 / Day 3 PM — OOS Forecast HAR-RV (FTEI family)")
    log("=" * 68)

    all_results = {spec: {} for spec in SPECS}

    for idx_name in INDICES:
        log(f"\n>>> {idx_name}")
        rets, dates = load_returns(idx_name)
        log(f"    returns: {len(rets)} obs")

        panel_base = build_har_panel(rets, dates, horizon=21)

        for spec, kernel in SPECS.items():
            log(f"    [{spec}] rolling FTEI ...")
            ftei = rolling_ftei_series_generic(rets, dates, kernel, name=f"FTEI_{spec.replace('-','_')}")
            panel = panel_base.join(ftei)
            fc = recursive_forecast_generic(
                panel,
                ftei_col=ftei.name,
                insample_end="2010-12-31",
                refit_every=63,
            )
            res = evaluate(fc)
            all_results[spec][idx_name] = res
            log(f"    [{spec}]  R2_OOS(M0)={res['OOS_R2_M0']:.4f}  "
                f"R2_OOS(M1)={res['OOS_R2_M1']:.4f}  "
                f"ΔR2={res['OOS_R2_CT_M1_vs_M0']:+.4f}  "
                f"DM(HLN)={res['DM_test']['dm_hln']:+.2f}  "
                f"CW={res['CW_test']['cw_stat']:+.2f}  "
                f"p_CW={res['CW_test']['p_value_one_sided']:.3f}")

    emit_oos_table_family(all_results, OUT_DIR / "tables" / "table_oos.tex")
    log(f"\n[OK] LaTeX table → {OUT_DIR/'tables/table_oos.tex'}")

    with (OUT_DIR / "oos_forecast_family_summary.json").open("w", encoding="utf-8") as f:
        json.dump({
            "utc_completed": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "in_sample_end": "2010-12-31",
            "refit_every_days": 63,
            "horizon_days": 21,
            "specs": list(SPECS.keys()),
            "results": all_results,
        }, f, indent=2, default=str)
    log(f"[OK] JSON summary → {OUT_DIR/'oos_forecast_family_summary.json'}")


if __name__ == "__main__":
    main()
