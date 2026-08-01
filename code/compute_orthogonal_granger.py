"""
compute_orthogonal_granger.py -- Sprint 6 M3(2)
================================================
Referee-response replication addressing Referee B concern M3(2):
"mechanical overlap between the 252-day FTEI window and the VIX_t
21-day-forward horizon may induce a spurious contemporaneous
correlation".

Module B of compute_referee_response.py showed that shifting VIX to
its pure-forward 22-day lead VIX_{t+22} SHARPENS the beta magnitude
(|t| 40--50% larger), which already reverses the mechanical-overlap
concern. This script closes the gap the other way: it asks whether
FTEI_t retains predictive power for future VIX AFTER partialling out
today's VIX from the future VIX -- i.e. the orthogonalized (Granger-
causality) form of the M3(2) test.

Model
-----
By the Frisch--Waugh--Lovell theorem, the two-step orthogonalization

  Step 1:  VIX_{t+22} = a + gamma * VIX_t + eta_t
  Step 2:  eta_hat_t  = c + delta * FTEI_t + controls + err_t

is numerically equivalent to the single joint regression

  VIX_{t+22} = alpha + beta_1 FTEI_t + beta_2 VIX_t
             + beta_3 RV_t + beta_4 Liq_t + u_t                    (*)

with beta_1 = delta. We estimate (*) directly for transparency.

Granger causality: FTEI_t Granger-causes VIX_{t+22} (in the mean, given
VIX_t) iff beta_1 in (*) is significantly non-zero. Under H0: beta_1 = 0
we compute:
  (a) HAC (Newey--West, lag 22) t-statistic and Wald p-value
  (b) F-test for excluding FTEI_t vs. an unrestricted model that also
      includes FTEI_{t-1}, FTEI_{t-2} (lag-3 Granger causality test)

Reproducibility invariants
--------------------------
  * Canonical FTEI-R2 (input = r_t^2)
  * 252-day rolling window, step-size 5 trading days
  * VIX_{t+22} := VIX 22 trading days AFTER the FTEI window midpoint
  * Newey--West HAC lag = 22 (matches the forward-shift horizon)
  * 3 US equity indices: S&P 500, NASDAQ Composite, Dow Jones

Output
------
  results_v2/orthogonal_granger/tables/table_orthogonal_granger.tex
  results_v2/orthogonal_granger/tables/regression_orthogonal_granger.csv
  results_v2/orthogonal_granger/summary.json
  results_v2/orthogonal_granger/run.log

License: Open Financial Data License v1.0 -- Academic Non-Commercial Use
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.fft import fft
from scipy.stats import f as f_dist

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
OUT_ROOT = (HERE.parent / "results_v2" / "orthogonal_granger").resolve()
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
LOG = OUT_ROOT / "run.log"

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAG = 22            # matches VIX_{t+22} forward-shift
VIX_HORIZON = 22        # trading days
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"

US_INDICES = {
    "S&P 500":          "GSPC.csv",
    "NASDAQ Composite": "IXIC.csv",
    "Dow Jones":        "DJI.csv",
}


def log(msg):
    line = f"[{datetime.utcnow().isoformat(timespec='seconds')}Z] {msg}"
    print(line)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_returns(csv_name):
    df = pd.read_csv(DATA_DIR / csv_name, skiprows=[1, 2])
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    close = close.loc[SAMPLE_START:SAMPLE_END]
    return np.log(close / close.shift(1)).dropna()


def load_vix():
    df = pd.read_csv(DATA_DIR / "VIXCLS.csv")
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    vix = pd.to_numeric(df["VIXCLS"], errors="coerce")
    return vix.loc[SAMPLE_START:SAMPLE_END].ffill().dropna()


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
    p = p[p > 0]
    return float(np.clip(-np.sum(p * np.log(p)) / (np.log(n // 2) + 1e-12),
                         0.0, 1.0))


def ftei_R2(r):
    return _spectral_ftei(r * r)


def build_time_series(name, csv, vix):
    """Panel of rolling FTEI, contemporaneous VIX, VIX_{t+22}, RV, Liq."""
    r_ser = load_returns(csv)
    r = r_ser.values
    dates = r_ser.index
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        mid_date = dates[mid]
        forward_date_idx = mid + VIX_HORIZON  # 22 trading days after mid
        if forward_date_idx >= len(dates):
            continue
        forward_date = dates[forward_date_idx]
        rows.append({
            "market":       name,
            "mid_date":     mid_date,
            "forward_date": forward_date,
            "FTEI":         ftei_R2(r[s:s + ROLLING_WINDOW]),
            "VIX_t":        vix.asof(mid_date),
            "VIX_fwd22":    vix.asof(forward_date),
            "RV":           r_ser.loc[:mid_date].tail(ROLLING_WINDOW).std(),
            "Liq":          r_ser.loc[:mid_date].tail(ROLLING_WINDOW).abs().mean(),
        })
    df = pd.DataFrame(rows).dropna(
        subset=["FTEI", "VIX_t", "VIX_fwd22", "RV", "Liq"]).reset_index(drop=True)
    df["FTEI_L1"] = df["FTEI"].shift(1)
    df["FTEI_L2"] = df["FTEI"].shift(2)
    return df


# ---------------------------------------------------------------------------
# Granger F-test (Wald form under HAC): unrestricted vs. restricted
# ---------------------------------------------------------------------------
def wald_f_test(model_full, restriction_names):
    """
    Wald F-test that all coefficients in `restriction_names` equal zero,
    using HAC covariance of the full model. Returns (F, p, df1, df2).
    """
    names = list(model_full.params.index)
    R = np.zeros((len(restriction_names), len(names)))
    for i, r_name in enumerate(restriction_names):
        R[i, names.index(r_name)] = 1.0
    beta = model_full.params.values.reshape(-1, 1)
    V = model_full.cov_params().values
    Rbeta = R @ beta
    RVRt = R @ V @ R.T
    W = float((Rbeta.T @ np.linalg.inv(RVRt) @ Rbeta).item())
    df1 = R.shape[0]
    df2 = int(model_full.nobs) - len(names)
    F = W / df1
    p = 1.0 - f_dist.cdf(F, df1, df2)
    return F, p, df1, df2


def _star(p):
    if p < 0.001: return r"$^{***}$"
    if p < 0.01:  return r"$^{**}$"
    if p < 0.05:  return r"$^{*}$"
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if LOG.exists():
        LOG.unlink()
    log("=" * 68)
    log("Sprint 6 M3(2): orthogonalized Granger test on VIX_{t+22}")
    log("Response to Referee B: does FTEI_t contain predictive info about")
    log("future VIX beyond what today's VIX already contains?")
    log("=" * 68)

    vix = load_vix()
    log(f"VIX loaded: {len(vix)} obs")

    all_results = {}
    for name, csv in US_INDICES.items():
        log(f"\n>>> {name}")
        df = build_time_series(name, csv, vix)
        log(f"    T = {len(df)} FTEI observations (mid-date grid)")

        # ------ SPEC A: baseline (no VIX_t control) --------------
        X_A = sm.add_constant(df[["FTEI", "RV", "Liq"]].astype(float))
        y_A = df["VIX_fwd22"].astype(float)
        m_A = sm.OLS(y_A, X_A).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAG})
        b_A, t_A, p_A = m_A.params["FTEI"], m_A.tvalues["FTEI"], m_A.pvalues["FTEI"]
        log(f"    [A] baseline (no VIX_t):    "
            f"beta_FTEI={b_A:+.4f}  t={t_A:+.2f}  p={p_A:.3g}")

        # ------ SPEC B: orthogonalized (control VIX_t) -----------
        X_B = sm.add_constant(df[["FTEI", "VIX_t", "RV", "Liq"]].astype(float))
        m_B = sm.OLS(y_A, X_B).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAG})
        b_B, t_B, p_B = m_B.params["FTEI"], m_B.tvalues["FTEI"], m_B.pvalues["FTEI"]
        gamma, gt = m_B.params["VIX_t"], m_B.tvalues["VIX_t"]
        log(f"    [B] orthogonalized:         "
            f"beta_FTEI={b_B:+.4f}  t={t_B:+.2f}  p={p_B:.3g}"
            f"  (gamma_VIXt={gamma:+.3f}, t={gt:+.1f})")

        # ------ SPEC C: lag-3 Granger (FTEI_L1, FTEI_L2 added) ---
        df_C = df.dropna(subset=["FTEI_L1", "FTEI_L2"]).reset_index(drop=True)
        X_C = sm.add_constant(df_C[["FTEI", "FTEI_L1", "FTEI_L2",
                                    "VIX_t", "RV", "Liq"]].astype(float))
        y_C = df_C["VIX_fwd22"].astype(float)
        m_C = sm.OLS(y_C, X_C).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAG})
        F, pF, df1, df2 = wald_f_test(m_C, ["FTEI", "FTEI_L1", "FTEI_L2"])
        log(f"    [C] lag-3 Granger Wald-F:   F({df1},{df2})={F:.2f}  "
            f"p={pF:.3g}")

        all_results[name] = {
            "T":                 int(len(df)),
            "baseline":          {"beta": float(b_A), "t": float(t_A),
                                  "p": float(p_A)},
            "orthogonalized":    {"beta": float(b_B), "t": float(t_B),
                                  "p": float(p_B),
                                  "gamma_VIXt": float(gamma),
                                  "t_gamma": float(gt)},
            "granger_lag3":      {"F": float(F),  "p": float(pF),
                                  "df1": int(df1), "df2": int(df2)},
        }

    # -----------------------------------------------------------------------
    # LaTeX table
    # -----------------------------------------------------------------------
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\caption{Orthogonalized Granger test that "
                 r"$\FTEIRb_t$ predicts $\text{VIX}_{t+22}$ beyond the "
                 r"contemporaneous $\text{VIX}_t$. Column (A) is the baseline "
                 r"pure-forward regression of Module~B in Section~\ref{sec:identification} "
                 r"(no $\text{VIX}_t$ control). Column (B) adds $\text{VIX}_t$ "
                 r"as a control, so the reported $\hat\beta_\text{FTEI}$ is the "
                 r"Frisch--Waugh--Lovell projection of $\text{VIX}_{t+22}$ onto "
                 r"$\FTEIRb_t$ after partialling out $\text{VIX}_t$. Column (C) "
                 r"is the lag-3 Granger Wald test that "
                 r"$\FTEIRb_t, \FTEIRb_{t-1}, \FTEIRb_{t-2}$ jointly do not "
                 r"enter, again controlling for $\text{VIX}_t$. HAC "
                 r"(Newey--West) standard errors with $\text{lag} = 22$ "
                 r"matching the forward horizon.}")
    lines.append(r"\label{tab:orthogonal_granger}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{5pt}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Index & (A) $\hat\beta_\text{FTEI}$ [baseline] "
                 r"& (B) $\hat\beta_\text{FTEI}$ [orth.] "
                 r"& (B) $\hat\gamma_{\text{VIX}_t}$ "
                 r"& (C) Wald $F$ [lag-3] \\")
    lines.append(r"\midrule")
    for name, R in all_results.items():
        b_A, t_A, p_A = R["baseline"]["beta"], R["baseline"]["t"], R["baseline"]["p"]
        b_B, t_B, p_B = R["orthogonalized"]["beta"], R["orthogonalized"]["t"], R["orthogonalized"]["p"]
        g,   tg      = R["orthogonalized"]["gamma_VIXt"], R["orthogonalized"]["t_gamma"]
        F, pF        = R["granger_lag3"]["F"], R["granger_lag3"]["p"]
        lines.append(f"{name} "
                     f"& {b_A:+.4f}{_star(p_A)} "
                     f"& {b_B:+.4f}{_star(p_B)} "
                     f"& {g:+.3f} "
                     f"& {F:.2f}{_star(pF)} " + r"\\")
        lines.append(f" & $[t={t_A:+.2f}]$ "
                     f"& $[t={t_B:+.2f}]$ "
                     f"& $[t={tg:+.2f}]$ "
                     f"& $[p={pF:.3g}]$ " + r"\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    lines.append(r"\item \textit{Notes.} Canonical $\FTEIRb$ (input $=r_t^2$), "
                 r"252-day rolling window with step-size 5 trading days; "
                 r"$\text{VIX}_{t+22}$ is the VIX evaluated 22 trading days "
                 r"after the FTEI window midpoint. Column (B) reads: FTEI "
                 r"Granger-causes future VIX in the mean (controlling for "
                 r"today's VIX) iff the (B) coefficient is significantly "
                 r"non-zero. Column (C) is the joint HAC-Wald test that all "
                 r"three FTEI lags may be excluded. "
                 r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    (OUT_ROOT / "tables" / "table_orthogonal_granger.tex").write_text(
        "\n".join(lines), encoding="utf-8")
    log(f"\n[OK] Table -> {OUT_ROOT / 'tables/table_orthogonal_granger.tex'}")

    # CSV
    rows_csv = []
    for name, R in all_results.items():
        rows_csv.append({
            "index":              name,
            "T":                  R["T"],
            "beta_A_baseline":    R["baseline"]["beta"],
            "t_A":                R["baseline"]["t"],
            "p_A":                R["baseline"]["p"],
            "beta_B_orth":        R["orthogonalized"]["beta"],
            "t_B":                R["orthogonalized"]["t"],
            "p_B":                R["orthogonalized"]["p"],
            "gamma_VIXt":         R["orthogonalized"]["gamma_VIXt"],
            "t_gamma":            R["orthogonalized"]["t_gamma"],
            "F_C_granger_lag3":   R["granger_lag3"]["F"],
            "p_C":                R["granger_lag3"]["p"],
            "df1":                R["granger_lag3"]["df1"],
            "df2":                R["granger_lag3"]["df2"],
        })
    pd.DataFrame(rows_csv).to_csv(OUT_ROOT / "tables" / "regression_orthogonal_granger.csv",
                                  index=False, encoding="utf-8")

    (OUT_ROOT / "summary.json").write_text(json.dumps({
        "utc_completed":       datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "spec":                "canonical FTEI-R2, orthogonalized Granger",
        "response_to_referee": "M3(2) mechanical overlap + reverse causation",
        "horizon_trading_days": VIX_HORIZON,
        "hac_lag":             HAC_LAG,
        "results":             all_results,
    }, indent=2, default=str), encoding="utf-8")

    log(f"[OK] Summary -> {OUT_ROOT / 'summary.json'}")
    log("Done.")


if __name__ == "__main__":
    main()
