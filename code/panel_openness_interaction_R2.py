"""
panel_openness_interaction_R2.py -- Path B P1-3
================================================
Canonical FTEI-R2 replication of the openness x VIX panel interaction
originally estimated on the FTEI-M LHS (Sprint 2C).

Purpose
-------
Section 5.6 of the main paper states "the qualitative conclusion is
invariant to substituting FTEI-R2 as LHS". This standalone script
generates the supporting evidence for that claim, using the exact
same panel construction, controls, and Chinn-Ito openness weights,
but with FTEI-R2 (input = r_t^2) as the outcome variable instead of
FTEI-M (input = log|r_t|).

Sister script to panel_openness_interaction.py; identical apart from
the FTEI variant. Outputs land in a parallel results directory so
the FTEI-M table remains the primary Section 5.6 reference.

License: Open Financial Data License v1.0 -- Academic Non-Commercial Use
"""
from __future__ import annotations

import sys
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
OUT_ROOT = (HERE.parent / "results_v2" / "openness_interaction_R2").resolve()
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
LOG = OUT_ROOT / "run.log"

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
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
    if n < 4: return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan
    p = S / tot; p = p[p > 0]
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
            "country": name,
            "openness": openness,
            "mid_date": dates[mid],
            "FTEI":  ftei_R2(r[s:s + ROLLING_WINDOW]),
        })
    df = pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)
    df["mid_date"] = pd.to_datetime(df["mid_date"])
    df["RV"]  = df["mid_date"].map(lambda d: r_ser.loc[:d].tail(ROLLING_WINDOW).std())
    df["Liq"] = df["mid_date"].map(lambda d: r_ser.loc[:d].tail(ROLLING_WINDOW).abs().mean())
    df["VIX"] = df["mid_date"].map(lambda d: vix.asof(d))
    df["VIX_x_open"] = df["VIX"] * df["openness"]
    return df


def main():
    if LOG.exists(): LOG.unlink()
    log("=" * 60)
    log("Path B P1-3: openness x VIX interaction, canonical FTEI-R2")
    log("=" * 60)

    vix = load_vix()
    log(f"VIX loaded: {len(vix)} obs")

    all_dfs = []
    for name, (csv, opn) in MARKETS.items():
        log(f">>> {name}  openness={opn:.2f}")
        try:
            d = build_country_panel(name, csv, opn, vix)
            log(f"    T={len(d)}")
            all_dfs.append(d)
        except Exception as e:
            log(f"    SKIP: {e}")

    panel = pd.concat(all_dfs, ignore_index=True)
    panel = panel.dropna(subset=["FTEI", "RV", "Liq", "VIX", "VIX_x_open"])
    log(f"\nPooled panel: N={len(panel)} obs across {panel['country'].nunique()} markets")

    X_base = sm.add_constant(panel[["RV", "Liq", "VIX"]].astype(float))
    m_base = sm.OLS(panel["FTEI"].astype(float), X_base).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    X_int = sm.add_constant(panel[["RV", "Liq", "VIX", "VIX_x_open"]].astype(float))
    m_int = sm.OLS(panel["FTEI"].astype(float), X_int).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    dummies = pd.get_dummies(panel["country"], prefix="c", drop_first=True).astype(float)
    X_fe = pd.concat([panel[["RV", "Liq", "VIX", "VIX_x_open"]].astype(float),
                      dummies.reset_index(drop=True)], axis=1)
    X_fe = sm.add_constant(X_fe)
    y_fe = panel["FTEI"].astype(float).reset_index(drop=True)
    m_fe = sm.OLS(y_fe, X_fe).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    def summarize(m, tag, has_interaction):
        params = np.asarray(m.params); bse = np.asarray(m.bse)
        tvals = np.asarray(m.tvalues); pvals = np.asarray(m.pvalues)
        out = {"tag": tag, "n": int(m.nobs), "r2": float(m.rsquared)}
        out["VIX"] = {"beta": float(params[3]), "se": float(bse[3]),
                      "t": float(tvals[3]), "p": float(pvals[3])}
        if has_interaction:
            out["VIX_x_open"] = {"beta": float(params[4]), "se": float(bse[4]),
                                 "t": float(tvals[4]), "p": float(pvals[4])}
        return out

    s_base = summarize(m_base, "pooled OLS", False)
    s_int  = summarize(m_int,  "pooled OLS + interaction", True)
    s_fe   = summarize(m_fe,   "country FE + interaction", True)

    log(f"\n[Base]   beta_vix = {s_base['VIX']['beta']:+.5f} "
        f"(t={s_base['VIX']['t']:+.2f}, p={s_base['VIX']['p']:.4g})")
    log(f"[Int]    beta_vix = {s_int['VIX']['beta']:+.5f} "
        f"(t={s_int['VIX']['t']:+.2f})")
    log(f"[Int]    beta_int = {s_int['VIX_x_open']['beta']:+.5f} "
        f"(t={s_int['VIX_x_open']['t']:+.2f}, p={s_int['VIX_x_open']['p']:.4g})")
    log(f"[FE]     beta_vix = {s_fe['VIX']['beta']:+.5f} "
        f"(t={s_fe['VIX']['t']:+.2f})")
    log(f"[FE]     beta_int = {s_fe['VIX_x_open']['beta']:+.5f} "
        f"(t={s_fe['VIX_x_open']['t']:+.2f}, p={s_fe['VIX_x_open']['p']:.4g})")

    def _star(p):
        if p < 0.001: return "$^{***}$"
        if p < 0.01:  return "$^{**}$"
        if p < 0.05:  return "$^{*}$"
        return ""

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\caption{FTEI-R2 replication of the openness $\times$ VIX "
                 r"panel interaction. Identical specification to "
                 r"Table~\ref{tab:openness_interaction} except that the "
                 r"outcome is $\FTEIRb_{it}$ (input $= r_t^2$) rather than "
                 r"$\FTEIM_{it}$. Openness is the Chinn--Ito KAOPEN index "
                 r"(normalized $[0,1]$, 2000--2020 average). Column (1) is "
                 r"the pooled baseline; columns (2) and (3) add the "
                 r"interaction, with and without country fixed effects. "
                 r"Standard errors are HAC (Newey--West, $5$ lags).}")
    lines.append(r"\label{tab:openness_interaction_R2}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r" & (1) Pooled & (2) Pooled + Int. & (3) FE + Int. \\")
    lines.append(r"\midrule")
    lines.append(f"$\\beta_{{\\VIX}}$ "
                 f"& {s_base['VIX']['beta']:+.5f}{_star(s_base['VIX']['p'])} "
                 f"& {s_int['VIX']['beta']:+.5f}{_star(s_int['VIX']['p'])} "
                 f"& {s_fe['VIX']['beta']:+.5f}{_star(s_fe['VIX']['p'])} " + r"\\")
    lines.append(f" & $[t={s_base['VIX']['t']:.2f}]$ "
                 f"& $[t={s_int['VIX']['t']:.2f}]$ "
                 f"& $[t={s_fe['VIX']['t']:.2f}]$ " + r"\\")
    lines.append(f"$\\beta_{{\\VIX \\times \\text{{Open}}}}$ "
                 f"& --- "
                 f"& {s_int['VIX_x_open']['beta']:+.5f}{_star(s_int['VIX_x_open']['p'])} "
                 f"& {s_fe['VIX_x_open']['beta']:+.5f}{_star(s_fe['VIX_x_open']['p'])} " + r"\\")
    lines.append(f" & --- "
                 f"& $[t={s_int['VIX_x_open']['t']:.2f}]$ "
                 f"& $[t={s_fe['VIX_x_open']['t']:.2f}]$ " + r"\\")
    lines.append(r"\midrule")
    lines.append(f"Country FE & No & No & Yes " + r"\\")
    lines.append(f"$R^2$ & {s_base['r2']:.3f} & {s_int['r2']:.3f} & {s_fe['r2']:.3f} " + r"\\")
    lines.append(f"$N$   & {s_base['n']} & {s_int['n']} & {s_fe['n']} " + r"\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    lines.append(r"\item \textit{Notes.} Canonical $\FTEIRb$ (input $= r_t^2$), "
                 r"$252$-day rolling window with step-size $5$. "
                 r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")
    (OUT_ROOT / "tables" / "table_openness_interaction_R2.tex").write_text(
        "\n".join(lines), encoding="utf-8")
    log(f"\n[OK] Table -> {OUT_ROOT/'tables/table_openness_interaction_R2.tex'}")

    (OUT_ROOT / "summary.json").write_text(json.dumps({
        "utc_completed": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "spec": "canonical FTEI-R2",
        "openness_values": {k: v[1] for k, v in MARKETS.items()},
        "pooled_baseline":         s_base,
        "pooled_with_interaction": s_int,
        "fe_with_interaction":     s_fe,
    }, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
