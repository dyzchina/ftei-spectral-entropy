"""
B4 — Cross-asset joint FTEI--VIX regression (SUR + Pooled Panel FE)
======================================================================
Response to reviewer concerns that the three US indices are not
independent evidence.

Two joint-estimation specifications:

  1. SUR (Seemingly Unrelated Regressions) across the three
     (spec, index) equations for a fixed spec:
       FTEI_t^{(i)} = a_i + b_vol^{(i)} RV_t^{(i)}
                          + b_liq^{(i)} Liq_t^{(i)}
                          + b_vix^{(i)} VIX_t + eps_t^{(i)}
     - Same-time cross-equation correlation absorbed via GLS.
     - Wald test H0: b_vix^{(1)} = b_vix^{(2)} = b_vix^{(3)}.

  2. Pooled Panel with index FE (Driscoll-Kraay SEs):
       FTEI_{it} = alpha_i + b_vol RV_{it} + b_liq Liq_{it}
                   + b_vix VIX_t + eps_{it}
     - Cross-sectionally and serially robust SEs.

Runs each spec (FTEI-M, FTEI-R1, FTEI-R2) separately.

Output:
  results_v2/joint_regression/regression_joint.csv
  results_v2/joint_regression/canonical_results_joint.json
  results_v2/joint_regression/tables/table_joint.tex
  results_v2/joint_regression/logs/run_joint.log
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ftei_main_v1_2 import (
    load_returns, load_vix, rolling_ftei,
    ftei_M, ftei_R1, ftei_R2,
    INDICES, ROLLING_WINDOW,
)

from linearmodels.system import SUR
from linearmodels.panel import PanelOLS

SPECS = {
    "FTEI-M":  ftei_M,
    "FTEI-R1": ftei_R1,
    "FTEI-R2": ftei_R2,
}

OUT_DIR = (HERE.parent / "results_v2" / "joint_regression").resolve()
TAB_DIR = OUT_DIR / "tables"
LOG_DIR = OUT_DIR / "logs"
LOG_PATH = LOG_DIR / "run_joint.log"


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_panel(spec_name: str, kernel):
    """Return {index: DataFrame[ftei,rv,liq,vix]} + long panel."""
    vix = load_vix()
    frames = {}
    long_rows = []
    for idx in INDICES:
        r, dates = load_returns(idx)
        f_df = rolling_ftei(r, dates, kernel)
        mid_idx = f_df["mid_idx"].values
        mid_dates = pd.DatetimeIndex(f_df["mid_date"].values)
        rv = pd.Series(r).rolling(ROLLING_WINDOW).std().values
        liq = pd.Series(np.abs(r)).rolling(ROLLING_WINDOW).mean().values
        X_rv = np.array([rv[i] for i in mid_idx], dtype=float)
        X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
        X_vix = vix.reindex(mid_dates, method="ffill").values.astype(float)
        y = f_df["FTEI"].values.astype(float)
        mask = ~(np.isnan(y) | np.isnan(X_rv) | np.isnan(X_liq) | np.isnan(X_vix))
        sub = pd.DataFrame({
            "date": mid_dates[mask],
            "ftei": y[mask],
            "rv":   X_rv[mask],
            "liq":  X_liq[mask],
            "vix":  X_vix[mask],
        }).set_index("date").sort_index()
        frames[idx] = sub
        for dt, row in sub.iterrows():
            long_rows.append({
                "date": dt, "index": idx,
                "ftei": row["ftei"], "rv": row["rv"],
                "liq": row["liq"], "vix": row["vix"],
            })
    long_df = pd.DataFrame(long_rows)
    return frames, long_df


def sur_fit(frames):
    """Build SUR system with common VIX exogenous but index-specific
    coefficient; return the fitted results."""
    equations = {}
    for idx, df in frames.items():
        eq_id = idx.replace(" ", "_").replace("&", "and")
        X = df[["rv", "liq", "vix"]].copy()
        X.insert(0, "const", 1.0)
        equations[eq_id] = {"dependent": df["ftei"], "exog": X}
    model = SUR(equations)
    return model.fit(cov_type="robust")


def sur_wald_beta_vix_equal(sur_res, eq_ids):
    """Wald test H0: beta_vix_{eq0} = beta_vix_{eq1} = beta_vix_{eq2}."""
    param_names = list(sur_res.params.index)
    idx_beta = {eq: [n for n in param_names
                     if n.startswith(f"{eq}_") and n.endswith("vix")][0]
                for eq in eq_ids}
    # Two-difference restrictions.
    R = np.zeros((2, len(param_names)))
    R[0, param_names.index(idx_beta[eq_ids[0]])] = 1
    R[0, param_names.index(idx_beta[eq_ids[1]])] = -1
    R[1, param_names.index(idx_beta[eq_ids[0]])] = 1
    R[1, param_names.index(idx_beta[eq_ids[2]])] = -1
    b = sur_res.params.values
    V = sur_res.cov.values
    Rb = R @ b
    Vw = R @ V @ R.T
    from numpy.linalg import solve
    w = float(Rb @ solve(Vw, Rb))
    from scipy.stats import chi2
    p = float(1.0 - chi2.cdf(w, df=2))
    return {"chi2": w, "df": 2, "p_value": p, "restrictions": R.tolist(),
            "param_names": param_names,
            "beta_vix_map": idx_beta}


def panel_fit(long_df):
    """PanelOLS with entity FE + Driscoll-Kraay clustered SEs."""
    df = long_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index(["index", "date"])
    from linearmodels.panel import PanelOLS
    y = df["ftei"]
    X = df[["rv", "liq", "vix"]]
    model = PanelOLS(y, X, entity_effects=True, drop_absorbed=True)
    # kernel="driscoll-kraay" for two-way robust SE.
    return model.fit(cov_type="kernel", kernel="bartlett",
                     bandwidth=5, cluster_entity=False)


def main():
    LOG_PATH.write_text("")
    log("B4 -- Cross-asset joint FTEI--VIX regression")
    log(f"Indices: {INDICES}")
    log(f"Specs:   {list(SPECS.keys())}")

    all_results = {}
    rows_tex = []

    for spec_name, kernel in SPECS.items():
        log(f"\n=== Spec = {spec_name} ===")
        frames, long_df = build_panel(spec_name, kernel)
        for idx in INDICES:
            log(f"  {idx}: n = {len(frames[idx])}")

        # SUR
        sur_res = sur_fit(frames)
        eq_ids = [idx.replace(" ", "_").replace("&", "and") for idx in INDICES]
        wald = sur_wald_beta_vix_equal(sur_res, eq_ids)
        # Extract per-equation beta_vix.
        sur_betas = {}
        for idx, eq in zip(INDICES, eq_ids):
            pname = wald["beta_vix_map"][eq]
            sur_betas[idx] = {
                "beta_vix":  float(sur_res.params[pname]),
                "se_vix":    float(sur_res.std_errors[pname]),
                "t_vix":     float(sur_res.tstats[pname]),
                "p_vix":     float(sur_res.pvalues[pname]),
            }
            log(f"  SUR {idx:17s}: beta_vix = {sur_betas[idx]['beta_vix']:+.6f}"
                f"  (t = {sur_betas[idx]['t_vix']:+.3f})")
        log(f"  SUR Wald H0(equal beta_vix): chi2={wald['chi2']:.3f} "
            f"(df=2)  p = {wald['p_value']:.3f}")

        # Panel FE
        panel_res = panel_fit(long_df)
        pooled_beta_vix = float(panel_res.params["vix"])
        pooled_se_vix   = float(panel_res.std_errors["vix"])
        pooled_t_vix    = float(panel_res.tstats["vix"])
        pooled_p_vix    = float(panel_res.pvalues["vix"])
        log(f"  Panel FE (entity FE, Bartlett-HAC lag=5):")
        log(f"    beta_vix_pooled = {pooled_beta_vix:+.6f}"
            f"  (SE {pooled_se_vix:.6f}, t = {pooled_t_vix:+.3f}, "
            f"p = {pooled_p_vix:.4f})")

        all_results[spec_name] = {
            "sur":  {idx: sur_betas[idx] for idx in INDICES},
            "sur_wald_equal_beta_vix": {
                "chi2": wald["chi2"], "df": wald["df"], "p_value": wald["p_value"],
            },
            "panel_fe": {
                "beta_vix": pooled_beta_vix, "se_vix": pooled_se_vix,
                "t_vix":    pooled_t_vix,    "p_vix":  pooled_p_vix,
                "n_obs":    int(panel_res.nobs),
                "r2":       float(panel_res.rsquared),
            },
        }

    # ------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------
    csv_rows = []
    for spec_name, res in all_results.items():
        for idx in INDICES:
            csv_rows.append({
                "spec": spec_name, "index": idx,
                "method": "SUR",
                "beta_vix": res["sur"][idx]["beta_vix"],
                "se_vix":   res["sur"][idx]["se_vix"],
                "t_vix":    res["sur"][idx]["t_vix"],
                "p_vix":    res["sur"][idx]["p_vix"],
            })
        csv_rows.append({
            "spec": spec_name, "index": "POOLED",
            "method": "PanelFE-DK",
            "beta_vix": res["panel_fe"]["beta_vix"],
            "se_vix":   res["panel_fe"]["se_vix"],
            "t_vix":    res["panel_fe"]["t_vix"],
            "p_vix":    res["panel_fe"]["p_vix"],
        })
        csv_rows.append({
            "spec": spec_name, "index": "WALD",
            "method": "SUR-Wald-Equal",
            "chi2": res["sur_wald_equal_beta_vix"]["chi2"],
            "p_value": res["sur_wald_equal_beta_vix"]["p_value"],
        })
    df_out = pd.DataFrame(csv_rows)
    csv_path = OUT_DIR / "regression_joint.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8")
    log(f"\n[Saved] {csv_path}")

    json_path = OUT_DIR / "canonical_results_joint.json"
    json_path.write_text(json.dumps({
        "component": "Cross-asset joint FTEI--VIX regression (SUR + Panel FE)",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "indices": INDICES,
        "specs": list(SPECS.keys()),
        "results": all_results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[Saved] {json_path}")

    # ------------------------------------------------------------
    # LaTeX table
    # ------------------------------------------------------------
    L = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{Cross-asset joint FTEI--VIX regression: "
             r"SUR per-equation estimates, SUR Wald test of "
             r"$\beta_{\VIX}^{(1)}=\beta_{\VIX}^{(2)}=\beta_{\VIX}^{(3)}$, "
             r"and pooled Panel-FE estimator.}")
    L.append(r"\label{tab:joint_regression}")
    L.append(r"\footnotesize")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{lcccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{3}{c}{SUR per-equation $\hat\beta_{\VIX}$ "
             r"($t$-stat)} & Panel FE \\")
    L.append(r"\cmidrule(lr){2-4}")
    L.append(r"Spec & S\&P 500 & NASDAQ Comp. & Dow Jones "
             r"& $\hat\beta_{\VIX}^{\mathrm{pooled}}$ ($t$-stat) \\")
    L.append(r"\midrule")

    stars = lambda p: ("^{***}" if p < 0.01 else "^{**}" if p < 0.05 else
                       "^{*}" if p < 0.10 else "")

    for spec_name, res in all_results.items():
        row = [spec_name]
        for idx in INDICES:
            r = res["sur"][idx]
            row.append(f"${r['beta_vix']:+.5f}{stars(r['p_vix'])}$ "
                       f"$({r['t_vix']:+.2f})$")
        pfe = res["panel_fe"]
        row.append(f"${pfe['beta_vix']:+.5f}{stars(pfe['p_vix'])}$ "
                   f"$({pfe['t_vix']:+.2f})$")
        L.append(" & ".join(row) + r" \\")

    L.append(r"\midrule")
    L.append(r"\multicolumn{5}{l}{\textit{SUR Wald test of "
             r"$H_0:\beta_{\VIX}^{(1)}=\beta_{\VIX}^{(2)}=\beta_{\VIX}^{(3)}$"
             r" (df=2):}} \\")
    for spec_name, res in all_results.items():
        w = res["sur_wald_equal_beta_vix"]
        L.append(f"{spec_name} & \\multicolumn{{4}}{{c}}{{"
                 f"$\\chi^2 = {w['chi2']:.2f}$, "
                 f"$p = {w['p_value']:.3f}$}} \\\\")

    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} SUR per-equation estimates from a "
             r"three-equation seemingly unrelated regression across "
             r"the S\&P 500, NASDAQ Composite, and Dow Jones Industrial "
             r"Average, robust cross-equation covariance. Panel FE is "
             r"a pooled OLS with entity (index) fixed effects and "
             r"Bartlett-kernel HAC standard errors (lag~$=5$). "
             r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    tex_path = TAB_DIR / "table_joint.tex"
    tex_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"[Saved] {tex_path}")

    # ------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------
    print("\n" + "=" * 78)
    print("B4 SUMMARY -- Cross-asset joint FTEI--VIX regression")
    print("=" * 78)
    for spec_name, res in all_results.items():
        print(f"\n{spec_name}:")
        for idx in INDICES:
            r = res["sur"][idx]
            print(f"  SUR {idx:17s} beta_vix = {r['beta_vix']:+.6f}  "
                  f"t = {r['t_vix']:+.3f}  p = {r['p_vix']:.4f}")
        w = res["sur_wald_equal_beta_vix"]
        print(f"  SUR-Wald H0(equal): chi2 = {w['chi2']:.3f}  "
              f"p = {w['p_value']:.3f}  "
              f"{'(cross-index HOMOGENEOUS)' if w['p_value']>0.10 else '(reject)'}")
        p = res["panel_fe"]
        print(f"  Pooled Panel FE:   beta_vix = {p['beta_vix']:+.6f}  "
              f"t = {p['t_vix']:+.3f}  p = {p['p_vix']:.4f}  "
              f"(n = {p['n_obs']})")


if __name__ == "__main__":
    main()
