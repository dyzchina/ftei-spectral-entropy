"""
DA-6 — Same-asset cross-asset placebo: FTEI(gold) vs GVZ.
=========================================================

Reproducibility package v1.0 (round R5).

Anchored to: section5_empirical.tex 'Cross-asset placebo' paragraph.
The main paper reports that on US equity (FTEI on equity returns) the
conditional coefficient on the *equity* VIX is ~3x that on OVX and null
on EVZ.  The DA-6 exercise flips the design: compute FTEI on the same
underlying (gold futures) and regress against the *same-asset* option-
implied vol (GVZ).  Two possible outcomes:

  (i)  If FTEI(gold) shows a comparable negative coefficient on GVZ,
       the pattern is a *same-underlying spectral--implied* phenomenon,
       generalising the US-equity result to other asset classes.
  (ii) If FTEI(gold) is null on GVZ, the negative FTEI--VIX association
       is genuinely US-equity-specific: same-underlying pairing is not
       sufficient.

Either outcome sharpens the interpretation.  This script reports the
truth, no editorial pre-commitment.

Model:
    FTEI(gold)_t = a_0 + a_1 * RV(gold)_t + a_2 * Liq(gold)_t
                        + b * GVZ_t + eps_t
with Newey--West HAC standard errors (lag = 5).

Output: OS Section S.4 Table `tab:same_asset_da6`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import pandas as pd
from scipy.fft import fft
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "results" / "robustness" / "same_asset_da6"
TABLE_DIR = OUT_DIR / "tables"
LOG_DIR = OUT_DIR / "logs"

for d in (TABLE_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


WINDOW = 252
STEP = 5
HAC_LAGS = 5
EPS = 1e-8
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"


def _shannon(p: np.ndarray) -> float:
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x: np.ndarray) -> float:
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


FTEI_KERNELS = {
    "FTEI-M":  lambda r: _spectral_ftei(np.log(np.abs(r) + EPS)),
    "FTEI-R1": lambda r: _spectral_ftei(np.abs(r)),
    "FTEI-R2": lambda r: _spectral_ftei(r * r),
}


def load_gold() -> pd.Series:
    df = pd.read_csv(DATA_DIR / "GC_F.csv", parse_dates=["Date"])
    df = df.dropna(subset=["Adj Close"]).sort_values("Date").reset_index(drop=True)
    prices = df["Adj Close"].astype(float).to_numpy()
    dates = df["Date"].to_numpy()
    r = np.diff(np.log(prices))
    return pd.Series(r, index=pd.DatetimeIndex(dates[1:]),
                     name="r").loc[SAMPLE_START:SAMPLE_END]


def load_gvz() -> pd.Series:
    df = pd.read_csv(DATA_DIR / "GVZCLS.csv")
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    v = pd.to_numeric(df["GVZCLS"], errors="coerce")
    return v.loc[SAMPLE_START:SAMPLE_END].ffill().dropna()


def rolling_ftei_series(r: pd.Series, kernel: Callable) -> pd.DataFrame:
    values = r.to_numpy(dtype=float)
    dates = r.index
    rows = []
    for s in range(0, len(values) - WINDOW + 1, STEP):
        seg = values[s:s + WINDOW]
        ftei = kernel(seg)
        mid = s + WINDOW // 2
        rows.append({
            "mid_idx": mid,
            "date": dates[mid],
            "FTEI": ftei,
        })
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


def hac_regression(y: np.ndarray, Xcols: np.ndarray) -> dict:
    X = sm.add_constant(Xcols)
    m = sm.OLS(y, X).fit(cov_type="HAC",
                         cov_kwds={"maxlags": HAC_LAGS})
    # Last coefficient in params is GVZ (we'll ensure it's last).
    idx_gvz = X.shape[1] - 1
    return {
        "b_gvz": float(m.params[idx_gvz]),
        "se_gvz": float(m.bse[idx_gvz]),
        "t_gvz": float(m.tvalues[idx_gvz]),
        "p_gvz": float(m.pvalues[idx_gvz]),
        "a_vol": float(m.params[1]),
        "t_vol": float(m.tvalues[1]),
        "a_liq": float(m.params[2]),
        "t_liq": float(m.tvalues[2]),
        "R2": float(m.rsquared),
        "n": int(m.nobs),
    }


def _sig(p: float) -> str:
    if not np.isfinite(p): return ""
    if p < 0.001: return r"^{***}"
    if p < 0.01:  return r"^{**}"
    if p < 0.05:  return r"^{*}"
    return ""


def main() -> int:
    logfile = LOG_DIR / "run_da6.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(logfile, mode="w"), logging.StreamHandler()],
    )
    log = logging.getLogger("da6")
    log.info("DA-6 same-asset cross-asset placebo: FTEI(gold) vs GVZ")

    r = load_gold()
    gvz = load_gvz()
    log.info("Gold returns: T=%d  |  GVZ: T=%d", r.size, gvz.size)

    # Rolling controls
    vol_daily = pd.Series(r).rolling(WINDOW).std()
    liq_daily = pd.Series(r).abs().rolling(WINDOW).mean()

    rows = []
    for spec, kernel in FTEI_KERNELS.items():
        ftei_df = rolling_ftei_series(r, kernel)
        # Align at midpoint dates
        idx = ftei_df.set_index("date").index
        common = idx.intersection(gvz.index)
        # Pull FTEI, controls, GVZ at those dates
        y_all = ftei_df.set_index("date").loc[common, "FTEI"].to_numpy()
        # Controls at midpoint
        mid_ints = ftei_df.set_index("date").loc[common, "mid_idx"].to_numpy(dtype=int)
        # Align by *return* index for controls (mid_idx is int position)
        vol_arr = vol_daily.to_numpy(dtype=float)
        liq_arr = liq_daily.to_numpy(dtype=float)
        v_ctrl = vol_arr[mid_ints]
        l_ctrl = liq_arr[mid_ints]
        gvz_arr = gvz.loc[common].to_numpy(dtype=float)

        # Build X = [vol, liq, gvz]
        mask = np.isfinite(y_all) & np.isfinite(v_ctrl) & np.isfinite(l_ctrl) & np.isfinite(gvz_arr)
        y = y_all[mask]
        Xc = np.column_stack([v_ctrl[mask], l_ctrl[mask], gvz_arr[mask]])
        res = hac_regression(y, Xc)
        log.info(
            "  %s: n=%d, b_gvz=%.6f, SE=%.6f, t=%.2f, p=%.4f, "
            "R2=%.3f  (a_vol t=%.2f, a_liq t=%.2f)",
            spec, res["n"], res["b_gvz"], res["se_gvz"],
            res["t_gvz"], res["p_gvz"], res["R2"],
            res["t_vol"], res["t_liq"],
        )
        rows.append({
            "Underlying": "Gold futures",
            "IV index": "GVZ",
            "Spec": spec,
            "n": res["n"],
            "b_gvz": res["b_gvz"], "se_gvz": res["se_gvz"],
            "t_gvz": res["t_gvz"], "p_gvz": res["p_gvz"],
            "R2": res["R2"],
            "t_vol": res["t_vol"], "t_liq": res["t_liq"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "same_asset_da6.csv", index=False)
    log.info("Wrote %s", TABLE_DIR / "same_asset_da6.csv")

    # LaTeX table
    tex = [
        r"% DA-6 same-asset cross-asset placebo -- FTEI(gold) vs GVZ",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Same-asset cross-asset placebo (DA-6):"
        r" FTEI computed on gold-futures returns, regressed against the"
        r" gold ETF volatility index GVZ with realised-variance and"
        r" liquidity controls (Newey--West HAC, 5 lags). Test of whether"
        r" the FTEI--implied-vol negative sign generalises from US equity"
        r" to a same-underlying setting.}",
        r"\label{tab:same_asset_da6}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Underlying & IV & Spec & $n$ & $\hat b_{\mathrm{GVZ}}$ & SE & $t$"
        r" & $R^2$ \\",
        r"\midrule",
    ]
    for row in rows:
        tex.append(
            f"{row['Underlying']} & {row['IV index']} & {row['Spec']} & "
            f"{row['n']} & "
            f"${row['b_gvz']:+.6f}{_sig(row['p_gvz'])}$ & "
            f"{row['se_gvz']:.6f} & "
            f"{row['t_gvz']:+.2f} & "
            f"{row['R2']:.3f} \\\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TABLE_DIR / "table_same_asset_da6.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8")
    log.info("Wrote %s", TABLE_DIR / "table_same_asset_da6.tex")

    print()
    print("== DA-6 same-asset cross-asset placebo ==")
    print(f"{'Spec':>8} {'n':>6} {'b_GVZ':>11} {'t':>7} {'p':>8} {'R2':>7}")
    for row in rows:
        print(
            f"{row['Spec']:>8} {row['n']:>6} "
            f"{row['b_gvz']:>+11.6f} {row['t_gvz']:>+7.2f} "
            f"{row['p_gvz']:>8.4f} {row['R2']:>7.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
