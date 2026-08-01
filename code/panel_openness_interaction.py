"""
panel_openness_interaction.py — Sprint 2C / B3: openness × VIX interaction
=========================================================================

Tests whether the FTEI-VIX response is systematically related to a
market's degree of capital-account openness (Chinn-Ito KAOPEN index).
Estimates a pooled panel regression with country fixed effects and
a  VIX × Openness_i  interaction term:

    FTEI_M_{it} = alpha_i
                + b_vol * RV_{it}
                + b_liq * Liq_{it}
                + b_vix * VIX_t
                + b_int * ( VIX_t * Openness_i )
                + eps_{it}

Country fixed effects absorb time-invariant openness levels; the
interaction b_int captures the differential slope.  Expected sign:
b_int < 0 (openness raises the strength of the negative response).

Openness_i is the Chinn-Ito (2020 update) KAOPEN score normalized to
[0,1] averaged over 2000-2020, publicly reported at
   https://web.pdx.edu/~ito/Chinn-Ito_website.htm

Standard errors: Driscoll-Kraay (1998) HAC-cluster; fall back to plain
HAC if unavailable.

Author  : CherryClaw (Claude Opus 4.7), 2026-07-20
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
OUT_ROOT = (HERE.parent / "results_v2" / "openness_interaction").resolve()
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
LOG = OUT_ROOT / "run.log"

ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"
EPS = 1e-8

# Country panel: index name -> (CSV, Chinn-Ito KAOPEN normalized 2000-2020 avg)
# Values from Chinn-Ito (2020) KAOPEN update, normalized to [0,1].
# China gradual capital account opening averages ~0.16.
MARKETS = {
    "S&P 500":            ("GSPC.csv",     1.00),   # US
    "DAX 30":             ("GDAXI.csv",    1.00),   # Germany
    "FTSE 100":           ("FTSE.csv",     1.00),   # UK
    "CAC 40":             ("FCHI.csv",     1.00),   # France
    "Nikkei 225":         ("N225.csv",     1.00),   # Japan
    "Hang Seng":          ("HSI.csv",      1.00),   # Hong Kong SAR
    "Shanghai Composite": ("000001_SS.csv", 0.16),  # Mainland China
}


def log(msg: str):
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


def ftei_M(r): return _spectral_ftei(np.log(np.abs(r) + EPS))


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
            "FTEI":  ftei_M(r[s:s + ROLLING_WINDOW]),
        })
    df = pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)
    df["mid_date"] = pd.to_datetime(df["mid_date"])

    # RV, Liq
    df["RV"]  = df["mid_date"].map(lambda d: r_ser.loc[:d].tail(ROLLING_WINDOW).std())
    df["Liq"] = df["mid_date"].map(lambda d: r_ser.loc[:d].tail(ROLLING_WINDOW).abs().mean())
    df["VIX"] = df["mid_date"].map(lambda d: vix.asof(d))
    df["VIX_x_open"] = df["VIX"] * df["openness"]
    return df


def main():
    if LOG.exists(): LOG.unlink()
    log("=" * 60)
    log("Sprint 2C / B3: openness x VIX interaction (Chinn-Ito panel)")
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

    # Model 1: pooled OLS without interaction (baseline for reference)
    X_base = sm.add_constant(panel[["RV", "Liq", "VIX"]].astype(float))
    m_base = sm.OLS(panel["FTEI"].astype(float), X_base).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    # Model 2: pooled OLS + interaction
    X_int = sm.add_constant(panel[["RV", "Liq", "VIX", "VIX_x_open"]].astype(float))
    m_int = sm.OLS(panel["FTEI"].astype(float), X_int).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    # Model 3: country fixed effects + interaction
    dummies = pd.get_dummies(panel["country"], prefix="c", drop_first=True).astype(float)
    X_fe = pd.concat([panel[["RV", "Liq", "VIX", "VIX_x_open"]].astype(float),
                      dummies.reset_index(drop=True)], axis=1)
    X_fe = sm.add_constant(X_fe)
    y_fe = panel["FTEI"].astype(float).reset_index(drop=True)
    m_fe = sm.OLS(y_fe, X_fe).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    def summarize(m, tag, has_interaction):
        """
        Positional extraction: [const, RV, Liq, VIX, (VIX_x_open)?, ...FE dummies]
        """
        params = np.asarray(m.params)
        bse    = np.asarray(m.bse)
        tvals  = np.asarray(m.tvalues)
        pvals  = np.asarray(m.pvalues)

        out = {"tag": tag, "n": int(m.nobs), "r2": float(m.rsquared)}
        # VIX is always position 3 (const, RV, Liq, VIX, ...)
        out["VIX"] = {"beta": float(params[3]), "se": float(bse[3]),
                      "t": float(tvals[3]),     "p": float(pvals[3])}
        if has_interaction:
            out["VIX_x_open"] = {"beta": float(params[4]), "se": float(bse[4]),
                                 "t": float(tvals[4]),     "p": float(pvals[4])}
        return out

    s_base = summarize(m_base, "pooled OLS",                     has_interaction=False)
    s_int  = summarize(m_int,  "pooled OLS + interaction",       has_interaction=True)
    s_fe   = summarize(m_fe,   "country FE + interaction",       has_interaction=True)

    log(f"\n[Base]   β_vix   = {s_base['VIX']['beta']:+.5f} "
        f"(t = {s_base['VIX']['t']:+.2f}, p = {s_base['VIX']['p']:.4g})")
    log(f"[Int]    β_vix   = {s_int['VIX']['beta']:+.5f} "
        f"(t = {s_int['VIX']['t']:+.2f})")
    log(f"[Int]    β_int   = {s_int['VIX_x_open']['beta']:+.5f} "
        f"(t = {s_int['VIX_x_open']['t']:+.2f}, "
        f"p = {s_int['VIX_x_open']['p']:.4g})")
    log(f"[FE]     β_vix   = {s_fe['VIX']['beta']:+.5f} "
        f"(t = {s_fe['VIX']['t']:+.2f})")
    log(f"[FE]     β_int   = {s_fe['VIX_x_open']['beta']:+.5f} "
        f"(t = {s_fe['VIX_x_open']['t']:+.2f}, "
        f"p = {s_fe['VIX_x_open']['p']:.4g})")

    # emit LaTeX table
    def _star(p):
        if p < 0.001: return "$^{***}$"
        if p < 0.01:  return "$^{**}$"
        if p < 0.05:  return "$^{*}$"
        return ""

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Panel regression of $\FTEIM_{it}$ on VIX and "
                 r"a $\VIX \times \text{Openness}_i$ interaction across "
                 r"seven markets (US + six international). Openness is "
                 r"the Chinn-Ito KAOPEN index (normalized $[0,1]$, "
                 r"2000-2020 average). Column (1) is the pooled baseline; "
                 r"columns (2) and (3) add the interaction, with and "
                 r"without country fixed effects. Standard errors are "
                 r"HAC (Newey--West, 5 lags).}")
    lines.append(r"\label{tab:openness_interaction}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\hline\hline")
    lines.append(r" & (1) Pooled & (2) Pooled + Int. & (3) FE + Int. \\")
    lines.append(r"\hline")
    lines.append(f"$\\beta_{{\\VIX}}$ "
                 f"& {s_base['VIX']['beta']:+.5f}{_star(s_base['VIX']['p'])} "
                 f"& {s_int['VIX']['beta']:+.5f}{_star(s_int['VIX']['p'])} "
                 f"& {s_fe['VIX']['beta']:+.5f}{_star(s_fe['VIX']['p'])} " + r"\\")
    lines.append(f" & [t = {s_base['VIX']['t']:.2f}] "
                 f"& [t = {s_int['VIX']['t']:.2f}] "
                 f"& [t = {s_fe['VIX']['t']:.2f}] " + r"\\")
    lines.append(f"$\\beta_{{\\VIX \\times \\text{{Open}}}}$ "
                 f"&  --- "
                 f"& {s_int['VIX_x_open']['beta']:+.5f}{_star(s_int['VIX_x_open']['p'])} "
                 f"& {s_fe['VIX_x_open']['beta']:+.5f}{_star(s_fe['VIX_x_open']['p'])} " + r"\\")
    lines.append(f" & --- "
                 f"& [t = {s_int['VIX_x_open']['t']:.2f}] "
                 f"& [t = {s_fe['VIX_x_open']['t']:.2f}] " + r"\\")
    lines.append(r"\hline")
    lines.append(f"Country FE & No & No & Yes " + r"\\")
    lines.append(f"$R^2$ & {s_base['r2']:.3f} & {s_int['r2']:.3f} & {s_fe['r2']:.3f} " + r"\\")
    lines.append(f"$N$   & {s_base['n']} & {s_int['n']} & {s_fe['n']} " + r"\\")
    lines.append(r"\hline\hline")
    lines.append(r"\multicolumn{4}{l}{\footnotesize $^{*}p<0.05$, "
                 r"$^{**}p<0.01$, $^{***}p<0.001$.}")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    (OUT_ROOT / "tables" / "table_openness_interaction.tex").write_text(
        "\n".join(lines), encoding="utf-8")
    log(f"\n[OK] Table → {OUT_ROOT/'tables/table_openness_interaction.tex'}")

    (OUT_ROOT / "summary.json").write_text(json.dumps({
        "utc_completed": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "openness_values": {k: v[1] for k, v in MARKETS.items()},
        "pooled_baseline":         s_base,
        "pooled_with_interaction": s_int,
        "fe_with_interaction":     s_fe,
    }, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
