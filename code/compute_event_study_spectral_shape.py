"""
P0-2 (strengthened) — Exogenous spectral-shape shock event-study
==================================================================

Reproducibility package v1.0 (round R5).

Anchored to: section3_asymptotic_theory.tex Remark~\ref{rem:tautology}.
The tautology remark ends: "Definitive falsification would require an
exogenous shock that alters spectral shape while holding persistence
fixed---a setting we do not observe in the current dataset and flag as
an event-study opportunity...".  This script attempts precisely that
event-study with two candidate exogenous shocks:

  Event 1: DECIMALISATION (NYSE)
      Rollout : 2001-01-29 (pilot) --> 2001-04-09 (full)
      Anchor  : 2001-04-09  (all NYSE stocks decimalised)
      Rationale: tick size fell from 1/16 to 0.01 -> microstructure
                 noise power (high-frequency component of the return
                 spectrum) is mechanically reduced -> FTEI shape must
                 shift while fundamental persistence is unchanged.

  Event 2: Reg NMS full implementation
      Anchor  : 2007-10-08  (final phase implementation)
      Rationale: consolidated the national market system;
                 microstructure regime change without volatility
                 fundamentals shift.

Design: for each event, compute pre/post window means of
    FTEI (on 252-day rolling windows, all three specs)
    VIX  (log-VIX, contemporaneous)
    RV   (realised variance, 252-day rolling)
Pre-window : [event-2y, event-0.5y]
Post-window: [event+0.5y, event+2y]

Test statistic: normalised t-ratio
    t_FTEI = mean(FTEI_post - FTEI_pre) / SE(FTEI diff, HAC)
    t_VIX  = mean(log VIX_post - log VIX_pre) / SE(log VIX diff)
    t_RV   = mean(log RV_post - log RV_pre) / SE(log RV diff)

Interpretation: a shock that alters spectral shape while leaving
persistence unchanged yields |t_FTEI| significant while |t_VIX|,
|t_RV| are near zero.

Output: OS Section S.4 Table `tab:event_study_spectral_shape`.
"""

from __future__ import annotations

import logging
import sys
from datetime import timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.fft import fft
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "results" / "identification" / "event_study_spectral_shape"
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
EPS = 1e-8
HAC_LAGS = 5

EVENTS = [
    {"name": "Decimalisation (NYSE)",
     "date": pd.Timestamp("2001-04-09")},
    {"name": "Reg NMS full implementation",
     "date": pd.Timestamp("2007-10-08")},
]

# Pre / post window offsets (in years) relative to event date.
# Convention (matches _window_mask function):
#   start_yrs = FURTHER boundary from the event (2 years)
#   end_yrs   = CLOSER   boundary to the event (0.5 years)
# So the pre-window is  [event - 2y, event - 0.5y]
# and the post-window is [event + 0.5y, event + 2y].
PRE_START_YRS = 2.0
PRE_END_YRS   = 0.5
POST_START_YRS = 2.0
POST_END_YRS   = 0.5


def _shannon(p): p = p[p > 0]; return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x):
    n = len(x)
    if n < 4: return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan
    p = S / tot
    return float(np.clip(_shannon(p) / (np.log(len(p)) + 1e-12), 0.0, 1.0))


FTEI_KERNELS = {
    "FTEI-M":  lambda r: _spectral_ftei(np.log(np.abs(r) + EPS)),
    "FTEI-R1": lambda r: _spectral_ftei(np.abs(r)),
    "FTEI-R2": lambda r: _spectral_ftei(r * r),
}


def load_returns(fname: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / fname, parse_dates=["Date"])
    df = df.dropna(subset=["Adj Close"]).sort_values("Date").reset_index(drop=True)
    prices = df["Adj Close"].astype(float).to_numpy()
    dates = df["Date"].to_numpy()
    r = np.diff(np.log(prices))
    return pd.Series(r, index=pd.DatetimeIndex(dates[1:]), name="r")


def load_vix() -> pd.Series:
    df = pd.read_csv(DATA_DIR / "VIXCLS.csv")
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return pd.to_numeric(df["VIXCLS"], errors="coerce").ffill().dropna()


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


def rolling_rv(r: pd.Series) -> pd.Series:
    return (r ** 2).rolling(WINDOW).sum().dropna()


def _window_mask(idx: pd.DatetimeIndex, event: pd.Timestamp,
                 start_yrs: float, end_yrs: float, side: str,
                 min_days: int = 60):
    """side='pre': [max(idx.min(), event - start_yrs), event - end_yrs].
       side='post': [event + end_yrs, min(idx.max(), event + start_yrs)].
    If the resulting window is shorter than min_days (calendar days),
    the mask is still returned but the count may be small."""
    if side == "pre":
        a_target = event - timedelta(days=int(365.25 * start_yrs))
        b = event - timedelta(days=int(365.25 * end_yrs))
        a = max(a_target, idx.min())
    else:
        a = event + timedelta(days=int(365.25 * end_yrs))
        b_target = event + timedelta(days=int(365.25 * start_yrs))
        b = min(b_target, idx.max())
    return (idx >= a) & (idx <= b)


def hac_diff_test(pre_vals: np.ndarray, post_vals: np.ndarray):
    """OLS: y = alpha + beta*post_dummy, HAC SE.  Returns (delta, SE, t, p, n_pre, n_post)."""
    # Filter non-finite values (e.g. NaN from partial rolling windows near boundaries).
    pre_vals = pre_vals[np.isfinite(pre_vals)]
    post_vals = post_vals[np.isfinite(post_vals)]
    n_pre, n_post = pre_vals.size, post_vals.size
    if n_pre < 15 or n_post < 15:
        return None
    y = np.concatenate([pre_vals, post_vals])
    D = np.concatenate([np.zeros(n_pre), np.ones(n_post)])
    if y.size < 30:
        return None
    X = sm.add_constant(D)
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return {
        "delta": float(m.params[1]),
        "se":    float(m.bse[1]),
        "t":     float(m.tvalues[1]),
        "p":     float(m.pvalues[1]),
        "n_pre": int(n_pre),
        "n_post": int(n_post),
        "mean_pre": float(pre_vals.mean()),
        "mean_post": float(post_vals.mean()),
    }


def main():
    logfile = LOG_DIR / "run_event_study.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(logfile, mode="w"), logging.StreamHandler()],
    )
    log = logging.getLogger("event")
    log.info("P0-2 event-study: exogenous spectral-shape shocks")

    vix = load_vix()

    all_rows = []
    for ev in EVENTS:
        log.info("=== Event: %s at %s ===", ev["name"], ev["date"].date())
        for label, fname in INDICES:
            r = load_returns(fname)
            rv = rolling_rv(r)
            for spec, kernel in FTEI_KERNELS.items():
                fs = rolling_ftei_series(r, kernel)

                # FTEI diff
                m_pre = _window_mask(fs.index, ev["date"],
                                     PRE_START_YRS, PRE_END_YRS, "pre")
                m_post = _window_mask(fs.index, ev["date"],
                                      POST_START_YRS, POST_END_YRS, "post")
                pre = fs.values[m_pre]; post = fs.values[m_post]
                r_ftei = hac_diff_test(pre, post)

                # log-VIX diff (same event date, same index-agnostic VIX)
                m_pre_v = _window_mask(vix.index, ev["date"],
                                       PRE_START_YRS, PRE_END_YRS, "pre")
                m_post_v = _window_mask(vix.index, ev["date"],
                                        POST_START_YRS, POST_END_YRS, "post")
                lvix = np.log(vix)
                r_vix = hac_diff_test(lvix.values[m_pre_v],
                                       lvix.values[m_post_v])

                # log-RV diff (index-specific)
                m_pre_rv = _window_mask(rv.index, ev["date"],
                                        PRE_START_YRS, PRE_END_YRS, "pre")
                m_post_rv = _window_mask(rv.index, ev["date"],
                                         POST_START_YRS, POST_END_YRS, "post")
                lrv = np.log(rv + EPS)
                r_rv = hac_diff_test(lrv.values[m_pre_rv],
                                     lrv.values[m_post_rv])

                row = {
                    "Event": ev["name"],
                    "Date": ev["date"].strftime("%Y-%m-%d"),
                    "Index": label,
                    "Spec": spec,
                    "FTEI_pre": r_ftei["mean_pre"] if r_ftei else np.nan,
                    "FTEI_post": r_ftei["mean_post"] if r_ftei else np.nan,
                    "dFTEI":    r_ftei["delta"] if r_ftei else np.nan,
                    "t_FTEI":   r_ftei["t"]     if r_ftei else np.nan,
                    "p_FTEI":   r_ftei["p"]     if r_ftei else np.nan,
                    "dLogVIX":  r_vix["delta"] if r_vix else np.nan,
                    "t_LogVIX": r_vix["t"]     if r_vix else np.nan,
                    "p_LogVIX": r_vix["p"]     if r_vix else np.nan,
                    "dLogRV":   r_rv["delta"] if r_rv else np.nan,
                    "t_LogRV":  r_rv["t"]     if r_rv else np.nan,
                    "p_LogRV":  r_rv["p"]     if r_rv else np.nan,
                    "n_pre":    r_ftei["n_pre"] if r_ftei else 0,
                    "n_post":   r_ftei["n_post"] if r_ftei else 0,
                }
                log.info(
                    "  %s %s: dFTEI=%+.4f (t=%.2f, p=%.3f) | "
                    "dLogVIX=%+.3f (t=%.2f) | dLogRV=%+.3f (t=%.2f)",
                    label, spec, row["dFTEI"], row["t_FTEI"], row["p_FTEI"],
                    row["dLogVIX"], row["t_LogVIX"],
                    row["dLogRV"], row["t_LogRV"],
                )
                all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df.to_csv(TABLE_DIR / "event_study_spectral_shape.csv", index=False)
    log.info("Wrote %s", TABLE_DIR / "event_study_spectral_shape.csv")

    # LaTeX table (main + supplementary)
    tex = [
        r"% Event-study of exogenous spectral-shape shocks (P0-2)",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Event-study of exogenous spectral-shape shocks."
        r" Pre-window: $[T_{\mathrm{event}}-2\mathrm{y},"
        r" T_{\mathrm{event}}-0.5\mathrm{y}]$;"
        r" post-window: $[T_{\mathrm{event}}+0.5\mathrm{y},"
        r" T_{\mathrm{event}}+2\mathrm{y}]$."
        r" HAC standard errors (Newey--West, 5 lags)."
        r" A shock that alters spectral shape without altering"
        r" fundamental persistence should yield significant $\Delta\FTEI$"
        r" while $\Delta\log\VIX$ and $\Delta\log\RV$ remain small.}",
        r"\label{tab:event_study_spectral_shape}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llllrrrrrr}",
        r"\toprule",
        r"Event & Index & Spec & Date &"
        r" $\Delta\FTEI$ & $t_{\FTEI}$ &"
        r" $\Delta\log\VIX$ & $t_{\log\VIX}$ &"
        r" $\Delta\log\RV$ & $t_{\log\RV}$ \\",
        r"\midrule",
    ]
    for row in all_rows:
        tex.append(
            f"{row['Event']} & {row['Index']} & {row['Spec']} & {row['Date']} & "
            f"{row['dFTEI']:+.4f} & {row['t_FTEI']:+.2f} & "
            f"{row['dLogVIX']:+.3f} & {row['t_LogVIX']:+.2f} & "
            f"{row['dLogRV']:+.3f} & {row['t_LogRV']:+.2f} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLE_DIR / "table_event_study_spectral_shape.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8")
    log.info("Wrote %s", TABLE_DIR / "table_event_study_spectral_shape.tex")

    print()
    print("== Event-study of exogenous spectral-shape shocks (P0-2) ==")
    print(f"{'Event':>18} {'Index':>10} {'Spec':>8} "
          f"{'dFTEI':>8} {'t':>6} {'dLogVIX':>8} {'t':>6} "
          f"{'dLogRV':>8} {'t':>6}")
    for row in all_rows:
        # abbreviate event
        ev = row["Event"].split()[0][:14]
        print(f"{ev:>18} {row['Index']:>10} {row['Spec']:>8} "
              f"{row['dFTEI']:>+8.4f} {row['t_FTEI']:>+6.2f} "
              f"{row['dLogVIX']:>+8.3f} {row['t_LogVIX']:>+6.2f} "
              f"{row['dLogRV']:>+8.3f} {row['t_LogRV']:>+6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
