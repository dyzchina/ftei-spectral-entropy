"""
VRP full-sample regression — replaces OS S.4.16 placeholder
============================================================

Reproducibility package v1.0 (round R5).

Anchored to: section5_empirical.tex 'The object being predicted' paragraph.
Placeholder (v1.0):   \hat a_1 = -0.031, |t| in [1.9,2.4] across three indices.
This script computes the *real* full-sample analogue.

Model:
    VRP_{t,t+21} = a_0 + a_1 * FTEI_t + eps_t
where
    VRP_{t,t+21} = VIX_t^2 * (21/252) - RV_{t,t+21}
    RV_{t,t+21} = sum_{s=t+1}^{t+21} r_s^2  (in the same units as VIX^2/252)

Note on units: VIX is quoted in annualised percent^2 space effectively;
we express VIX in decimal (raw / 100), square, and rescale by 21/252 to
project to the 21-day-ahead variance measure comparable to sum r^2 over
the same horizon.

Standard errors: HAC (Newey--West, lag = 5).

Output: OS Section S.4.16 Table `tab:vrp_regression`.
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
OUT_DIR = ROOT / "results" / "robustness" / "vrp"
TABLE_DIR = OUT_DIR / "tables"
LOG_DIR = OUT_DIR / "logs"

for d in (TABLE_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


INDICES = [
    ("S\\&P 500", "GSPC.csv"),
    ("NASDAQ",   "IXIC.csv"),
    ("Dow Jones", "DJI.csv"),
]
WINDOW = 252
STEP = 5
HAC_LAGS = 5
FORWARD_HORIZON = 21
EPS = 1e-8
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"


# ---------- FTEI kernel (mirrors ftei_main_v1_2.py) ----------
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


# ---------- Data ----------
def load_returns(fname: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / fname, parse_dates=["Date"])
    df = df.dropna(subset=["Adj Close"]).sort_values("Date").reset_index(drop=True)
    prices = df["Adj Close"].astype(float).to_numpy()
    dates = df["Date"].to_numpy()
    r = np.diff(np.log(prices))
    return pd.Series(r, index=pd.DatetimeIndex(dates[1:]),
                     name="r").loc[SAMPLE_START:SAMPLE_END]


def load_vix() -> pd.Series:
    df = pd.read_csv(DATA_DIR / "VIXCLS.csv")
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    v = pd.to_numeric(df["VIXCLS"], errors="coerce")
    return v.loc[SAMPLE_START:SAMPLE_END].ffill().dropna()


def rolling_ftei_series(r: pd.Series, kernel: Callable) -> pd.Series:
    values = r.to_numpy(dtype=float)
    dates = r.index
    rows = []
    for s in range(0, len(values) - WINDOW + 1, STEP):
        seg = values[s:s + WINDOW]
        ftei = kernel(seg)
        mid = s + WINDOW // 2
        rows.append((dates[mid], ftei))
    df = pd.DataFrame(rows, columns=["date", "FTEI"]).dropna(subset=["FTEI"])
    return df.set_index("date")["FTEI"]


def build_vrp(r: pd.Series, vix_daily: pd.Series) -> pd.Series:
    """VRP_{t,t+H} = VIX_t^2 * H/252  -  sum_{s=t+1..t+H} r_s^2.

    Both in the same units:  VIX quoted in percent -> divide by 100 for decimal
    volatility; VIX^2 is thus decimal-variance annualised.
    """
    # Align VIX to return dates.
    vix = vix_daily.reindex(r.index).ffill().dropna()
    common = r.index.intersection(vix.index)
    r_al = r.loc[common]
    v_al = vix.loc[common]
    vix_frac = v_al / 100.0
    iv_H = (vix_frac ** 2) * (FORWARD_HORIZON / 252.0)
    # 21-day-ahead realised variance (in decimal^2 units)
    r2 = r_al ** 2
    rv_H = r2.rolling(FORWARD_HORIZON).sum().shift(-FORWARD_HORIZON)
    vrp = iv_H - rv_H
    vrp.name = "VRP"
    return vrp.dropna()


# ---------- Regression ----------
def hac_regression(y: np.ndarray, x: np.ndarray) -> dict:
    """OLS y ~ 1 + x with Newey--West HAC (lag=HAC_LAGS)."""
    X = sm.add_constant(x)
    m = sm.OLS(y, X).fit(cov_type="HAC",
                         cov_kwds={"maxlags": HAC_LAGS})
    return {
        "a0": float(m.params[0]),
        "a1": float(m.params[1]),
        "se_a1": float(m.bse[1]),
        "t_a1": float(m.tvalues[1]),
        "p_a1": float(m.pvalues[1]),
        "R2": float(m.rsquared),
        "n": int(m.nobs),
    }


def _fmt(v: float, k: int = 3) -> str:
    if not np.isfinite(v):
        return "--"
    return f"{v:.{k}f}"


def _sig(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001: return r"^{***}"
    if p < 0.01:  return r"^{**}"
    if p < 0.05:  return r"^{*}"
    return ""


def main() -> int:
    logfile = LOG_DIR / "run_vrp.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(logfile, mode="w"), logging.StreamHandler()],
    )
    log = logging.getLogger("vrp")
    log.info("VRP full-sample regression (H=%d, window=%d)",
             FORWARD_HORIZON, WINDOW)

    vix_daily = load_vix()
    rows = []
    for label, fname in INDICES:
        log.info("=== %s ===", label)
        r = load_returns(fname)
        vrp = build_vrp(r, vix_daily)   # daily-frequency VRP series
        log.info("  VRP: n=%d, mean=%.5f, std=%.5f", vrp.size,
                 float(vrp.mean()), float(vrp.std()))

        for spec, kernel in FTEI_KERNELS.items():
            ftei_ser = rolling_ftei_series(r, kernel)
            # Align: only keep dates where both VRP (t) and FTEI (mid-day) exist
            common = ftei_ser.index.intersection(vrp.index)
            y = vrp.loc[common].to_numpy()
            x = ftei_ser.loc[common].to_numpy()
            res = hac_regression(y, x)
            log.info(
                "  %s: n=%d, a1=%.5f, SE=%.5f, t=%.2f, p=%.4f, R2=%.4f",
                spec, res["n"], res["a1"], res["se_a1"],
                res["t_a1"], res["p_a1"], res["R2"],
            )
            rows.append({
                "Index": label, "Spec": spec, "n": res["n"],
                "a1": res["a1"], "se": res["se_a1"], "t": res["t_a1"],
                "p": res["p_a1"], "R2": res["R2"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "vrp_regression.csv", index=False)
    log.info("Wrote %s", TABLE_DIR / "vrp_regression.csv")

    # LaTeX table
    tex = [
        r"% VRP full-sample regression -- generated by compute_vrp_regression.py",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Full-sample variance-risk-premium projection"
        r" $\mathrm{VRP}_{t,t+21} = a_0 + a_1\,\FTEI_t + \varepsilon_t$"
        r" with Newey--West HAC standard errors (5 lags). Sample:"
        r" 2000--2024 daily, aligned to FTEI midpoints.}",
        r"\label{tab:vrp_regression}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Index & Spec & $\hat a_1$ & SE & $t$ & $p$ & $R^2$ \\",
        r"\midrule",
    ]
    for row in rows:
        tex.append(
            f"{row['Index']} & {row['Spec']} & "
            f"${_fmt(row['a1'], 4)}{_sig(row['p'])}$ & "
            f"{_fmt(row['se'], 4)} & "
            f"{_fmt(row['t'], 2)} & "
            f"{_fmt(row['p'], 4)} & "
            f"{_fmt(row['R2'], 4)} \\\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}\footnotesize",
        r"\item Significance stars: $^{*}p<0.05$, $^{**}p<0.01$,"
        r" $^{***}p<0.001$.",
        r"\end{tablenotes}",
        r"\end{table}",
    ]
    (TABLE_DIR / "table_vrp_regression.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )
    log.info("Wrote %s", TABLE_DIR / "table_vrp_regression.tex")

    print()
    print("== VRP full-sample regression ==")
    print(f"{'Index':>10} {'Spec':>8} {'n':>6} {'a1':>10} {'t':>7} {'p':>8} {'R2':>8}")
    for row in rows:
        print(
            f"{row['Index']:>10} {row['Spec']:>8} {row['n']:>6} "
            f"{row['a1']:>+10.5f} {row['t']:>+7.2f} {row['p']:>8.4f} "
            f"{row['R2']:>8.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
