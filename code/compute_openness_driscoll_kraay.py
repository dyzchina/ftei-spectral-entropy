"""
compute_openness_driscoll_kraay.py -- Sprint 6 M3(4)
=====================================================
Referee-response replication for main-paper Section 5.3 promise
"a Driscoll--Kraay robustness column is reported in Online
Supplement S.4.4".

Purpose
-------
Independent standalone script (not an augmentation of existing HAC
scripts) that re-estimates the openness x VIX panel interaction of
Section 5.3 with Driscoll--Kraay (1998) spatially-and-serially-
correlation-consistent (SCC) standard errors, addressing Referee B
concern M3(4): the Newey--West HAC in the original specification
treats each country as an independent time series and ignores
cross-country error correlation induced by global risk factors
(VIX, global business cycle). Driscoll--Kraay is robust to arbitrary
cross-sectional dependence in u_{it} while retaining serial-
correlation robustness up to lag L.

Formula (Driscoll and Kraay, Review of Economics and Statistics, 1998):
  Let h_t = sum_i x_{it} * u_{it}  in R^k (cross-sectional score aggregator)
  Let Gamma_l = (1/T) * sum_{t=l+1}^{T} h_t h_{t-l}'
  Then S_DK  = Gamma_0 + sum_{l=1}^{L} (1 - l/(L+1)) * (Gamma_l + Gamma_l')
  and V_DK   = T * (X'X)^{-1} S_DK (X'X)^{-1}     [Newey--West Bartlett]

L is chosen by the Newey--West (1994) rule L = floor(4 (T/100)^(2/9)).
Reported alongside HAC (Newey--West) column for direct comparison.

Reproducibility invariants (frozen from panel_openness_interaction_R2.py):
  * Canonical FTEI-R2 (input = r_t^2)
  * 252-day rolling window, step-size 5
  * Chinn--Ito KAOPEN normalized [0,1], 2000--2020 average
  * 7 markets: SPX, DAX, FTSE, CAC, N225, HSI, SSE

Output
------
  results_v2/openness_dk/tables/table_openness_driscoll_kraay.tex
  results_v2/openness_dk/tables/regression_openness_dk.csv
  results_v2/openness_dk/summary.json
  results_v2/openness_dk/run.log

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

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
OUT_ROOT = (HERE.parent / "results_v2" / "openness_dk").resolve()
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
LOG = OUT_ROOT / "run.log"

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5  # NW comparator column
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"

MARKETS = {
    "S&P 500":            ("GSPC.csv",     1.00),
    "DAX 30":             ("GDAXI.csv",    1.00),
    "FTSE 100":           ("FTSE.csv",     1.00),
    "CAC 40":             ("FCHI.csv",     1.00),
    "Nikkei 225":         ("N225.csv",     1.00),
    "Hang Seng":          ("HSI.csv",      1.00),
    "Shanghai Composite": ("000001_SS.csv", 0.16),
}


def log(msg):
    line = f"[{datetime.utcnow().isoformat(timespec='seconds')}Z] {msg}"
    print(line)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------
# Data loading (frozen to panel_openness_interaction_R2.py conventions)
# ---------------------------------------------------------------------------
def load_returns(csv_name):
    df = pd.read_csv(DATA_DIR / csv_name, skiprows=[1, 2])
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    close = close.loc[SAMPLE_START:SAMPLE_END]
    ser = np.log(close / close.shift(1)).dropna()
    return ser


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
    """Canonical FTEI-R2: spectral entropy of squared returns."""
    return _spectral_ftei(r * r)


def build_country_panel(name, csv, openness, vix):
    r_ser = load_returns(csv)
    r = r_ser.values
    dates = r_ser.index
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "country":  name,
            "openness": openness,
            "mid_date": dates[mid],
            "FTEI":     ftei_R2(r[s:s + ROLLING_WINDOW]),
        })
    df = pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)
    df["mid_date"] = pd.to_datetime(df["mid_date"])
    df["RV"]  = df["mid_date"].map(lambda d: r_ser.loc[:d].tail(ROLLING_WINDOW).std())
    df["Liq"] = df["mid_date"].map(lambda d: r_ser.loc[:d].tail(ROLLING_WINDOW).abs().mean())
    df["VIX"] = df["mid_date"].map(lambda d: vix.asof(d))
    df["VIX_x_open"] = df["VIX"] * df["openness"]
    return df


# ---------------------------------------------------------------------------
# Driscoll--Kraay SCC estimator (manual implementation, auditable)
# ---------------------------------------------------------------------------
def driscoll_kraay_cov(X, u, time_idx, L=None):
    """
    Driscoll--Kraay (1998) HAC-panel SCC covariance estimator.

    Parameters
    ----------
    X : (N, k) design matrix (already includes constant if desired)
    u : (N,) OLS residual vector
    time_idx : (N,) integer time index per observation (0..T-1)
    L : int, Bartlett bandwidth (Newey--West 1994 rule if None)

    Returns
    -------
    V_DK : (k, k) covariance matrix of beta_hat
    L    : bandwidth actually used
    """
    X = np.asarray(X, dtype=float)
    u = np.asarray(u, dtype=float)
    time_idx = np.asarray(time_idx, dtype=int)

    n, k = X.shape
    T = int(time_idx.max()) + 1

    if L is None:
        L = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
        L = max(L, 1)

    # h_t = sum_i x_{it} * u_{it} in R^k  --> stacked into (T, k)
    H = np.zeros((T, k), dtype=float)
    for t in range(T):
        mask = (time_idx == t)
        if mask.any():
            H[t, :] = (X[mask, :] * u[mask, None]).sum(axis=0)

    # Gamma_0
    S = H.T @ H / T
    # Bartlett-weighted lag terms
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        Gl = H[l:, :].T @ H[:-l, :] / T
        S = S + w * (Gl + Gl.T)

    XtX_inv = np.linalg.inv(X.T @ X)
    V_DK = T * XtX_inv @ S @ XtX_inv
    return V_DK, L


def dk_inference(y, X, time_idx, L=None):
    """OLS point estimates with Driscoll--Kraay SE, t, p."""
    from scipy.stats import norm
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    V, L_used = driscoll_kraay_cov(X, u, time_idx, L=L)
    se = np.sqrt(np.diag(V))
    tval = beta / se
    pval = 2.0 * (1.0 - norm.cdf(np.abs(tval)))
    return {
        "beta": beta,
        "se":   se,
        "t":    tval,
        "p":    pval,
        "L":    L_used,
        "n":    len(y),
        "r2":   1.0 - np.sum(u**2) / np.sum((y - y.mean())**2),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if LOG.exists():
        LOG.unlink()
    log("=" * 68)
    log("Sprint 6 M3(4): openness x VIX interaction, Driscoll--Kraay SCC SE")
    log("Response to Referee B: cross-sectional error dependence robustness")
    log("=" * 68)

    vix = load_vix()
    log(f"VIX loaded: {len(vix)} obs")

    all_dfs = []
    for name, (csv, opn) in MARKETS.items():
        log(f">>> {name}  openness={opn:.2f}")
        try:
            d = build_country_panel(name, csv, opn, vix)
            log(f"    T_i = {len(d)}")
            all_dfs.append(d)
        except Exception as e:
            log(f"    SKIP: {e}")

    panel = pd.concat(all_dfs, ignore_index=True)
    panel = panel.dropna(subset=["FTEI", "RV", "Liq", "VIX", "VIX_x_open"])

    # Common time grid: use mid_date -> integer time index
    unique_t = sorted(panel["mid_date"].unique())
    t_map = {d: k for k, d in enumerate(unique_t)}
    panel = panel.copy()
    panel["t_idx"] = panel["mid_date"].map(t_map).astype(int)
    log(f"\nPooled panel: N={len(panel)} obs,  T={len(unique_t)} time points, "
        f"{panel['country'].nunique()} markets")

    y = panel["FTEI"].astype(float).values

    # -----------------------------------------------------------------------
    # Column (1): pooled OLS baseline (no interaction) with DK SE
    # -----------------------------------------------------------------------
    X_base = sm.add_constant(panel[["RV", "Liq", "VIX"]].astype(float)).values
    res_base = dk_inference(y, X_base, panel["t_idx"].values)
    log(f"[DK-Base]  beta_vix = {res_base['beta'][3]:+.5f}  "
        f"t = {res_base['t'][3]:+.2f}  p = {res_base['p'][3]:.4g}  "
        f"L = {res_base['L']}")

    # -----------------------------------------------------------------------
    # Column (2): pooled + interaction, DK SE
    # -----------------------------------------------------------------------
    X_int = sm.add_constant(panel[["RV", "Liq", "VIX", "VIX_x_open"]].astype(float)).values
    res_int = dk_inference(y, X_int, panel["t_idx"].values)
    log(f"[DK-Int]   beta_vix = {res_int['beta'][3]:+.5f}  "
        f"t = {res_int['t'][3]:+.2f}")
    log(f"[DK-Int]   beta_int = {res_int['beta'][4]:+.5f}  "
        f"t = {res_int['t'][4]:+.2f}  p = {res_int['p'][4]:.4g}")

    # -----------------------------------------------------------------------
    # Column (3): country FE + interaction, DK SE
    # -----------------------------------------------------------------------
    dummies = pd.get_dummies(panel["country"], prefix="c", drop_first=True).astype(float)
    X_fe_df = pd.concat([panel[["RV", "Liq", "VIX", "VIX_x_open"]].astype(float).reset_index(drop=True),
                         dummies.reset_index(drop=True)], axis=1)
    X_fe = sm.add_constant(X_fe_df).values
    res_fe = dk_inference(y, X_fe, panel["t_idx"].values)
    log(f"[DK-FE]    beta_vix = {res_fe['beta'][3]:+.5f}  "
        f"t = {res_fe['t'][3]:+.2f}")
    log(f"[DK-FE]    beta_int = {res_fe['beta'][4]:+.5f}  "
        f"t = {res_fe['t'][4]:+.2f}  p = {res_fe['p'][4]:.4g}")

    # -----------------------------------------------------------------------
    # HAC (Newey--West) comparator column, replicating the main-paper spec
    # -----------------------------------------------------------------------
    m_fe_hac = sm.OLS(y, X_fe).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    log(f"[HAC-FE]   beta_int = {m_fe_hac.params[4]:+.5f}  "
        f"t = {m_fe_hac.tvalues[4]:+.2f}  p = {m_fe_hac.pvalues[4]:.4g}")

    # -----------------------------------------------------------------------
    # Output LaTeX (Online Supplement S.4.4 table)
    # -----------------------------------------------------------------------
    def _star(p):
        if p < 0.001: return r"$^{***}$"
        if p < 0.01:  return r"$^{**}$"
        if p < 0.05:  return r"$^{*}$"
        return ""

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\caption{Openness $\times$ VIX interaction under "
                 r"Driscoll--Kraay standard errors. Specification is identical "
                 r"to Table~\ref{tab:openness_interaction_R2} except that "
                 r"standard errors are computed via the "
                 r"\citet{DriscollKraay1998} SCC estimator "
                 r"(Bartlett kernel, bandwidth $L = "
                 f"{res_fe['L']}"
                 r"$ chosen by the \citet{NeweyWest1994} rule "
                 r"$L = \lfloor 4(T/100)^{2/9} \rfloor$), which is robust to "
                 r"arbitrary cross-sectional dependence in $u_{it}$ in "
                 r"addition to serial correlation up to lag $L$. Column (4) "
                 r"reports the fixed-effects Newey--West HAC comparator "
                 r"(main-paper specification) for direct benchmarking.}")
    lines.append(r"\label{tab:openness_driscoll_kraay}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r" & (1) DK Pooled & (2) DK Pooled+Int. & (3) DK FE+Int. "
                 r"& (4) HAC FE+Int. \\")
    lines.append(r"\midrule")
    lines.append(f"$\\beta_{{\\VIX}}$ "
                 f"& {res_base['beta'][3]:+.5f}{_star(res_base['p'][3])} "
                 f"& {res_int['beta'][3]:+.5f}{_star(res_int['p'][3])} "
                 f"& {res_fe['beta'][3]:+.5f}{_star(res_fe['p'][3])} "
                 f"& {m_fe_hac.params[3]:+.5f}{_star(m_fe_hac.pvalues[3])} "
                 + r"\\")
    lines.append(f" & $[t={res_base['t'][3]:.2f}]$ "
                 f"& $[t={res_int['t'][3]:.2f}]$ "
                 f"& $[t={res_fe['t'][3]:.2f}]$ "
                 f"& $[t={m_fe_hac.tvalues[3]:.2f}]$ " + r"\\")
    lines.append(f"$\\beta_{{\\VIX \\times \\text{{Open}}}}$ "
                 f"& --- "
                 f"& {res_int['beta'][4]:+.5f}{_star(res_int['p'][4])} "
                 f"& {res_fe['beta'][4]:+.5f}{_star(res_fe['p'][4])} "
                 f"& {m_fe_hac.params[4]:+.5f}{_star(m_fe_hac.pvalues[4])} "
                 + r"\\")
    lines.append(f" & --- "
                 f"& $[t={res_int['t'][4]:.2f}]$ "
                 f"& $[t={res_fe['t'][4]:.2f}]$ "
                 f"& $[t={m_fe_hac.tvalues[4]:.2f}]$ " + r"\\")
    lines.append(r"\midrule")
    lines.append(r"Country FE & No & No & Yes & Yes \\")
    lines.append(r"Cross-sec.\ dep.\ robust & Yes & Yes & Yes & No \\")
    lines.append(f"$L$ (bandwidth) & {res_base['L']} & {res_int['L']} "
                 f"& {res_fe['L']} & {HAC_LAGS} " + r"\\")
    lines.append(f"$R^2$ & {res_base['r2']:.3f} & {res_int['r2']:.3f} "
                 f"& {res_fe['r2']:.3f} & {m_fe_hac.rsquared:.3f} " + r"\\")
    lines.append(f"$N$   & {res_base['n']} & {res_int['n']} "
                 f"& {res_fe['n']} & {int(m_fe_hac.nobs)} " + r"\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    lines.append(r"\item \textit{Notes.} Canonical $\FTEIRb$ (input $= r_t^2$), "
                 r"$252$-day rolling window with step-size $5$. Openness is "
                 r"the \citet{ChinnIto2006} KAOPEN index (normalized $[0,1]$, "
                 r"2000--2020 average). Driscoll--Kraay SE aggregates the "
                 r"cross-sectional score $h_t = \sum_i x_{it}\hat u_{it}$ "
                 r"before applying the Bartlett-weighted lag correction, "
                 r"delivering robustness to arbitrary cross-country residual "
                 r"correlation induced by global risk factors. "
                 r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    (OUT_ROOT / "tables" / "table_openness_driscoll_kraay.tex").write_text(
        "\n".join(lines), encoding="utf-8")
    log(f"\n[OK] Table -> {OUT_ROOT / 'tables/table_openness_driscoll_kraay.tex'}")

    # CSV: coefficient x column matrix, machine-readable
    csv_rows = []
    for tag, res, has_int in [
        ("DK_pooled",           res_base, False),
        ("DK_pooled_int",       res_int,  True),
        ("DK_FE_int",           res_fe,   True),
    ]:
        csv_rows.append({
            "column": tag,
            "beta_vix":     res["beta"][3],
            "se_vix":       res["se"][3],
            "t_vix":        res["t"][3],
            "p_vix":        res["p"][3],
            "beta_int":     res["beta"][4] if has_int else np.nan,
            "se_int":       res["se"][4]   if has_int else np.nan,
            "t_int":        res["t"][4]    if has_int else np.nan,
            "p_int":        res["p"][4]    if has_int else np.nan,
            "L_bandwidth":  res["L"],
            "R2":           res["r2"],
            "N":            res["n"],
        })
    csv_rows.append({
        "column": "HAC_FE_int",
        "beta_vix":     m_fe_hac.params[3],
        "se_vix":       m_fe_hac.bse[3],
        "t_vix":        m_fe_hac.tvalues[3],
        "p_vix":        m_fe_hac.pvalues[3],
        "beta_int":     m_fe_hac.params[4],
        "se_int":       m_fe_hac.bse[4],
        "t_int":        m_fe_hac.tvalues[4],
        "p_int":        m_fe_hac.pvalues[4],
        "L_bandwidth":  HAC_LAGS,
        "R2":           m_fe_hac.rsquared,
        "N":            int(m_fe_hac.nobs),
    })
    pd.DataFrame(csv_rows).to_csv(OUT_ROOT / "tables" / "regression_openness_dk.csv",
                                  index=False, encoding="utf-8")

    (OUT_ROOT / "summary.json").write_text(json.dumps({
        "utc_completed":       datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "spec":                "canonical FTEI-R2, Driscoll--Kraay SCC SE",
        "response_to_referee": "M3(4) cross-sectional error dependence",
        "openness_values":     {k: v[1] for k, v in MARKETS.items()},
        "bandwidth_rule":      "Newey-West (1994): floor(4(T/100)^(2/9))",
        "results": {
            "dk_pooled":     {"beta_vix": float(res_base["beta"][3]),
                              "t":       float(res_base["t"][3]),
                              "p":       float(res_base["p"][3]),
                              "L":       res_base["L"]},
            "dk_pooled_int": {"beta_int": float(res_int["beta"][4]),
                              "t":       float(res_int["t"][4]),
                              "p":       float(res_int["p"][4]),
                              "L":       res_int["L"]},
            "dk_fe_int":     {"beta_int": float(res_fe["beta"][4]),
                              "t":       float(res_fe["t"][4]),
                              "p":       float(res_fe["p"][4]),
                              "L":       res_fe["L"]},
            "hac_fe_int":    {"beta_int": float(m_fe_hac.params[4]),
                              "t":       float(m_fe_hac.tvalues[4]),
                              "p":       float(m_fe_hac.pvalues[4]),
                              "L":       HAC_LAGS},
        },
    }, indent=2, default=str), encoding="utf-8")

    log(f"[OK] Summary -> {OUT_ROOT / 'summary.json'}")
    log("Done.")


if __name__ == "__main__":
    main()
