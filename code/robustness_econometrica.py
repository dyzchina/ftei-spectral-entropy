"""
robustness_econometrica.py — Econometrica-tier robustness diagnostics
=====================================================================

Adds three referee-facing robustness checks on top of the FTEI-M main
regression:

  A5a  Newey--West (1994) / Andrews (1991) automatic HAC bandwidth
  A5b  Non-overlapping (step = 252) sanity check
  A4   Bai--Perron endogenous structural-break test (grid supF)

Reads the same raw CSV files as ftei_main_v1_2.py, replicates the
252-day rolling FTEI-M on the three US indices, and emits:

  results_v2/robustness_ecametric/tables/table_hac_andrews.tex
  results_v2/robustness_ecametric/tables/table_nonoverlap.tex
  results_v2/robustness_ecametric/tables/table_baiperron.tex
  results_v2/robustness_ecametric/run.log

Author  : CherryClaw (Claude Opus 4.7), 2026-07-20
"""
from __future__ import annotations

import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ftei_main_v1_2 import (  # noqa: E402
    DATA_DIR, ROLLING_WINDOW, EPS, INDICES, TICKER_TO_CSV,
    load_returns, load_vix, ftei_M,
)

OUT_ROOT = (HERE.parent / "results_v2" / "robustness_ecametric").resolve()
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_ROOT / "run.log"


def log(msg: str) -> None:
    line = f"[{datetime.utcnow().isoformat(timespec='seconds')}Z] {msg}"
    print(line)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ─────────────────────────────────────────────────────────────────
# Rolling FTEI-M (identical to main) but with configurable step size
# ─────────────────────────────────────────────────────────────────
def rolling_ftei_M(returns: np.ndarray, dates: pd.DatetimeIndex,
                   step: int) -> pd.DataFrame:
    rows = []
    for s in range(0, len(returns) - ROLLING_WINDOW + 1, step):
        seg = returns[s:s + ROLLING_WINDOW]
        ftei, _, _ = ftei_M(seg)
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "start_idx":  s,
            "mid_idx":    mid,
            "mid_date":   dates[mid],
            "FTEI":       ftei,
        })
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


def build_regressors(returns: np.ndarray, dates: pd.DatetimeIndex,
                     vix: pd.Series, ftei_df: pd.DataFrame):
    vol = pd.Series(returns).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(returns)).rolling(ROLLING_WINDOW).mean().values
    idx = ftei_df["mid_idx"].values
    mid_dates = pd.DatetimeIndex(ftei_df["mid_date"].values)
    y = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in idx], dtype=float)
    X_liq = np.array([liq[i] for i in idx], dtype=float)
    X_vix = vix.reindex(mid_dates, method="ffill").values.astype(float)
    m = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    return (y[m], X_vol[m], X_liq[m], X_vix[m], mid_dates[m])


# ─────────────────────────────────────────────────────────────────
# A5a — Newey-West (1994) automatic bandwidth
#       maxlags = floor(4 * (T/100)^(2/9))
# ─────────────────────────────────────────────────────────────────
def newey_west_lag(T: int) -> int:
    return int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))


def run_hac_variants(y, X_vol, X_liq, X_vix, tag: str) -> dict:
    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    T = len(y)
    lag_nw94 = newey_west_lag(T)
    out = {"tag": tag, "T": T, "lag_nw94": lag_nw94}
    for label, lag in [("baseline_lag5", 5),
                       ("nw94_auto", lag_nw94),
                       ("conservative_2xlag", 2 * lag_nw94)]:
        m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
        out[label] = {
            "beta_vix": float(m.params[3]),
            "se_vix":   float(m.bse[3]),
            "t_vix":    float(m.tvalues[3]),
            "p_vix":    float(m.pvalues[3]),
            "r2":       float(m.rsquared),
            "lag":      lag,
        }
    return out


# ─────────────────────────────────────────────────────────────────
# A4 — Bai-Perron style endogenous break test (grid supF)
#       For each candidate break date τ in [2004-01-01, 2016-12-31],
#       fit the model separately pre- and post-break, compute Chow F,
#       report supF and argmax τ*.
# ─────────────────────────────────────────────────────────────────
def bai_perron_supF(y, X_vol, X_liq, X_vix, mid_dates) -> dict:
    X_full = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    T = len(y)
    k = X_full.shape[1]

    rss_full = np.sum(sm.OLS(y, X_full).fit().resid ** 2)

    # search over candidate breaks in a middle window (15% trimming)
    lo = int(0.15 * T); hi = int(0.85 * T)
    candidates = list(range(lo, hi))

    best = {"F": -np.inf, "date": None, "idx": None}
    Fs = []
    for c in candidates:
        y1, y2 = y[:c], y[c:]
        X1, X2 = X_full[:c], X_full[c:]
        try:
            r1 = sm.OLS(y1, X1).fit().resid
            r2 = sm.OLS(y2, X2).fit().resid
        except Exception:
            continue
        rss_split = np.sum(r1 ** 2) + np.sum(r2 ** 2)
        num = (rss_full - rss_split) / k
        den = rss_split / (T - 2 * k)
        if den <= 0: continue
        F = num / den
        Fs.append((c, F))
        if F > best["F"]:
            best = {"F": F, "date": mid_dates[c], "idx": c}

    # Andrews (1993) critical values for supF, k=4 regressors, 15% trim
    # values from Andrews (1993, Table 1): 5% ≈ 16.20, 1% ≈ 21.16
    CRIT_5PCT = 16.20
    CRIT_1PCT = 21.16
    return {
        "supF": float(best["F"]),
        "break_date": str(best["date"].date()) if best["date"] is not None else None,
        "break_idx":  int(best["idx"]) if best["idx"] is not None else None,
        "T": T,
        "trim_lo": lo, "trim_hi": hi,
        "crit_5pct": CRIT_5PCT, "crit_1pct": CRIT_1PCT,
        "significant_5pct": bool(best["F"] > CRIT_5PCT),
        "significant_1pct": bool(best["F"] > CRIT_1PCT),
        "all_F": Fs,
    }


# ─────────────────────────────────────────────────────────────────
# LaTeX emitters
# ─────────────────────────────────────────────────────────────────
def _star(p):
    if p < 0.001: return "$^{***}$"
    if p < 0.01:  return "$^{**}$"
    if p < 0.05:  return "$^{*}$"
    return ""


def emit_hac_table(results: dict, path: Path):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{HAC bandwidth robustness for $\hat\beta_{\VIX}$ "
                 r"(FTEI-M, main regression). ``NW94'' uses the "
                 r"Newey--West (1994) automatic bandwidth "
                 r"$\lfloor 4(T/100)^{2/9}\rfloor$. Conservative doubles it.}")
    lines.append(r"\label{tab:hac_andrews}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\hline\hline")
    lines.append(r"Index & Baseline (lag 5) & NW94 auto & Conservative ($2\times$) \\")
    lines.append(r"\hline")
    for idx in INDICES:
        r = results[idx]
        idx_esc = idx.replace("&", r"\&")
        row_beta = [f"{r['baseline_lag5']['beta_vix']:.5f}{_star(r['baseline_lag5']['p_vix'])}",
                    f"{r['nw94_auto']['beta_vix']:.5f}{_star(r['nw94_auto']['p_vix'])}",
                    f"{r['conservative_2xlag']['beta_vix']:.5f}{_star(r['conservative_2xlag']['p_vix'])}"]
        row_t = [f"[t={r['baseline_lag5']['t_vix']:.2f}, lag={r['baseline_lag5']['lag']}]",
                 f"[t={r['nw94_auto']['t_vix']:.2f}, lag={r['nw94_auto']['lag']}]",
                 f"[t={r['conservative_2xlag']['t_vix']:.2f}, lag={r['conservative_2xlag']['lag']}]"]
        lines.append(idx_esc + " & " + " & ".join(row_beta) + r" \\")
        lines.append("        & " + " & ".join(row_t) + r" \\")
    lines.append(r"\hline\hline")
    lines.append(r"\multicolumn{4}{l}{\footnotesize $^{*}p<0.05$, "
                 r"$^{**}p<0.01$, $^{***}p<0.001$}")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines), encoding="utf-8")


def emit_nonoverlap_table(results: dict, path: Path):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Non-overlapping window robustness "
                 r"(FTEI-M, main regression, HAC lag = NW94 auto). "
                 r"Step size 5 (baseline) versus 252 (fully non-overlapping) "
                 r"and 126 (semi-annual).}")
    lines.append(r"\label{tab:nonoverlap}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\hline\hline")
    lines.append(r"Index & Step 5 (T$\approx$1{,}200) & Step 126 (T$\approx$48) & Step 252 (T$\approx$24) \\")
    lines.append(r"\hline")
    for idx in INDICES:
        r = results[idx]
        idx_esc = idx.replace("&", r"\&")
        row_beta = [f"{r['step5']['beta_vix']:.5f}{_star(r['step5']['p_vix'])}",
                    f"{r['step126']['beta_vix']:.5f}{_star(r['step126']['p_vix'])}",
                    f"{r['step252']['beta_vix']:.5f}{_star(r['step252']['p_vix'])}"]
        row_t = [f"[t={r['step5']['t_vix']:.2f}, T={r['step5']['T']}]",
                 f"[t={r['step126']['t_vix']:.2f}, T={r['step126']['T']}]",
                 f"[t={r['step252']['t_vix']:.2f}, T={r['step252']['T']}]"]
        lines.append(idx_esc + " & " + " & ".join(row_beta) + r" \\")
        lines.append("        & " + " & ".join(row_t) + r" \\")
    lines.append(r"\hline\hline")
    lines.append(r"\multicolumn{4}{l}{\footnotesize $^{*}p<0.05$, "
                 r"$^{**}p<0.01$, $^{***}p<0.001$. All standard errors "
                 r"use Newey--West (1994) automatic bandwidth.}")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines), encoding="utf-8")


def emit_baiperron_table(results: dict, path: Path):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Bai--Perron endogenous break test on the FTEI-M "
                 r"main regression. supF is the maximum Chow F-statistic "
                 r"over candidate break dates in the interior "
                 r"$[0.15T,\,0.85T]$ (Andrews 1993 trim). "
                 r"Critical values from Andrews (1993, Table 1) with "
                 r"$k=4$ regressors: $16.20$ at 5\%, $21.16$ at 1\%.}")
    lines.append(r"\label{tab:baiperron}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\hline\hline")
    lines.append(r"Index & supF & Break date & vs.\ 5\% crit & vs.\ 1\% crit \\")
    lines.append(r"\hline")
    for idx in INDICES:
        r = results[idx]
        sig5 = "reject" if r["significant_5pct"] else "cannot reject"
        sig1 = "reject" if r["significant_1pct"] else "cannot reject"
        idx_esc = idx.replace("&", r"\&")
        lines.append(f"{idx_esc} & {r['supF']:.2f} & {r['break_date']} & {sig5} & {sig1} " + r"\\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main():
    if LOG_PATH.exists(): LOG_PATH.unlink()
    log("=" * 60)
    log("Econometrica-tier robustness diagnostics")
    log("=" * 60)

    vix = load_vix()
    log(f"VIX loaded: {len(vix)} observations")

    hac_results = {}
    nonoverlap_results = {}
    baiperron_results = {}

    for idx_name in INDICES:
        log(f"\n>>> {idx_name}")
        rets, dates = load_returns(idx_name)
        log(f"    returns: {len(rets)} obs [{dates[0].date()} -> {dates[-1].date()}]")

        # step 5 (baseline)
        ftei5 = rolling_ftei_M(rets, dates, step=5)
        y, X_vol, X_liq, X_vix, mid = build_regressors(rets, dates, vix, ftei5)
        hac_results[idx_name] = run_hac_variants(y, X_vol, X_liq, X_vix, tag=idx_name)
        log(f"    HAC variants done, T={len(y)}, "
            f"NW94 lag={hac_results[idx_name]['lag_nw94']}")

        # step 126 and step 252
        step_out = {"step5": hac_results[idx_name]["nw94_auto"] |
                             {"T": hac_results[idx_name]["T"]}}
        for step in (126, 252):
            df_s = rolling_ftei_M(rets, dates, step=step)
            ys, Xvs, Xls, Xxs, _ = build_regressors(rets, dates, vix, df_s)
            if len(ys) < 8:
                step_out[f"step{step}"] = {"beta_vix": np.nan, "se_vix": np.nan,
                                            "t_vix": np.nan, "p_vix": 1.0,
                                            "r2": np.nan, "T": len(ys)}
                continue
            lag = max(1, newey_west_lag(len(ys)))
            m = sm.OLS(ys, sm.add_constant(np.column_stack([Xvs, Xls, Xxs]))
                       ).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
            step_out[f"step{step}"] = {
                "beta_vix": float(m.params[3]), "se_vix": float(m.bse[3]),
                "t_vix": float(m.tvalues[3]), "p_vix": float(m.pvalues[3]),
                "r2": float(m.rsquared), "T": len(ys),
            }
            log(f"    step={step}: T={len(ys)}, "
                f"beta_vix={m.params[3]:.5f}, t={m.tvalues[3]:.2f}")
        nonoverlap_results[idx_name] = step_out

        # Bai-Perron
        bp = bai_perron_supF(y, X_vol, X_liq, X_vix, mid)
        baiperron_results[idx_name] = bp
        log(f"    Bai-Perron: supF={bp['supF']:.2f}, "
            f"break={bp['break_date']}, "
            f"significant_5pct={bp['significant_5pct']}")

    # emit LaTeX
    emit_hac_table(hac_results, OUT_ROOT / "tables" / "table_hac_andrews.tex")
    emit_nonoverlap_table(nonoverlap_results, OUT_ROOT / "tables" / "table_nonoverlap.tex")
    emit_baiperron_table(baiperron_results, OUT_ROOT / "tables" / "table_baiperron.tex")
    log(f"\n[OK] Tables written to {OUT_ROOT/'tables'}/")

    # dump json summary
    import json
    summary = {
        "utc_completed": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "hac_variants":  hac_results,
        "non_overlap":   nonoverlap_results,
        "bai_perron":    {k: {kk: vv for kk, vv in v.items() if kk != "all_F"}
                          for k, v in baiperron_results.items()},
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                           encoding="utf-8")
    log(f"[OK] Summary → {OUT_ROOT/'summary.json'}")


if __name__ == "__main__":
    main()
