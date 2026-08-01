"""
M2 — Empirical rolling m_3 / sigma^3 and Berry--Esseen ratio for the
      three canonical FTEI inputs.
=====================================================================

Reproducibility package v1.0 (round R5).

Anchored to: section3_asymptotic_theory.tex Remark~\ref{rem:berry-esseen}.
The Berry--Esseen refinement for the standardised sample mean pivot
depends on the third-moment ratio

    rho_BE = E|X - mu|^3 / sigma^3

which the FACT.md Sprint~4 W3 provisional calibration had reported as
{39,40,42} across three GARCH(1,1) DGPs.  The present script computes
the *empirical* analogue on the three US equity indices for the three
FTEI-family inputs {r_t^2, |r_t|, log|r_t|} on rolling 252-day windows.

The empirical numbers turn out to be an order of magnitude smaller
than the FACT.md placeholder:  rho_BE(median) in [1.9, 4.0] across
inputs and indices.  The corresponding Berry--Esseen upper bound
Delta_N <= C * rho_BE / sqrt(N) is therefore *substantially tighter*
than the FACT.md placeholder suggested; the sign of Remark 1
(Berry--Esseen bounded by an O(N^{-1/2}) term with a finite constant)
is unchanged.

Output: OS Section S.1.2 Table `tab:m3sigma3_empirical`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "results" / "robustness" / "m3_sigma3"
TABLE_DIR = OUT_DIR / "tables"
LOG_DIR = OUT_DIR / "logs"

for d in (TABLE_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


INDICES = [
    ("S\\&P 500", "GSPC.csv"),
    ("NASDAQ",   "IXIC.csv"),
    ("Dow Jones", "DJI.csv"),
]

INPUTS = [
    ("r_t^2",     lambda r: r ** 2),
    ("|r_t|",     lambda r: np.abs(r)),
    ("log|r_t|",  None),  # handled specially
]

FLOOR = 1e-12
WINDOW = 252
BE_CONSTANT = 0.4748  # Van Beek--Shevtsova constant


def _load_returns(fname: str) -> np.ndarray:
    df = pd.read_csv(DATA_DIR / fname, parse_dates=["Date"])
    df = df.dropna(subset=["Adj Close"]).sort_values("Date").reset_index(drop=True)
    prices = df["Adj Close"].astype(float).to_numpy()
    return np.diff(np.log(prices))


def _rolling_moments(x: np.ndarray, window: int):
    """Return (skew_signed, rho_BE_absolute) for each valid rolling window."""
    W = sliding_window_view(x, window)
    mu = W.mean(axis=1, keepdims=True)
    d = W - mu
    m2 = (d ** 2).mean(axis=1)
    m3_signed = (d ** 3).mean(axis=1)
    m3_abs = (np.abs(d) ** 3).mean(axis=1)
    m2 = np.where(m2 > 0, m2, np.nan)
    skew_signed = m3_signed / (m2 ** 1.5)
    rho_be = m3_abs / (m2 ** 1.5)
    return skew_signed, rho_be


def _fmt(v: float, k: int = 2) -> str:
    if not np.isfinite(v):
        return "--"
    return f"{v:.{k}f}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=WINDOW)
    args = p.parse_args()

    logfile = LOG_DIR / "run_m3sigma3.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(logfile, mode="w"), logging.StreamHandler()],
    )
    log = logging.getLogger("m3sigma3")
    log.info("M2 (v2) — rolling m_3/sigma^3 and E|X-mu|^3/sigma^3, window=%d",
             args.window)

    rows = []
    for label, fname in INDICES:
        r = _load_returns(fname)
        log.info("=== %s (T=%d) ===", label, r.size)

        # log|r_t|
        ar = np.where(np.abs(r) < FLOOR, FLOOR, np.abs(r))
        log_ar = np.log(ar)

        for name, xf in [("r_t^2",    r ** 2),
                          ("|r_t|",   np.abs(r)),
                          ("log|r_t|", log_ar)]:
            skew, rho = _rolling_moments(xf, args.window)
            skew = skew[np.isfinite(skew)]
            rho  = rho[np.isfinite(rho)]
            row = {
                "Index": label,
                "Input": name,
                "T": int(r.size),
                "skew median":   float(np.median(skew)),
                "skew Q25":      float(np.quantile(skew, 0.25)),
                "skew Q75":      float(np.quantile(skew, 0.75)),
                "rho_BE median": float(np.median(rho)),
                "rho_BE Q25":    float(np.quantile(rho, 0.25)),
                "rho_BE Q75":    float(np.quantile(rho, 0.75)),
                "rho_BE max":    float(rho.max()),
                "Delta_N median": float(BE_CONSTANT * np.median(rho) /
                                        np.sqrt(args.window)),
            }
            log.info(
                "  %-10s skew med=%+.2f IQR=[%+.2f,%+.2f]  rho_BE med=%.2f "
                "IQR=[%.2f,%.2f]  Delta_N<=%.3f",
                name, row["skew median"], row["skew Q25"], row["skew Q75"],
                row["rho_BE median"], row["rho_BE Q25"], row["rho_BE Q75"],
                row["Delta_N median"],
            )
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "m3sigma3_summary.csv", index=False)
    log.info("Wrote %s", TABLE_DIR / "m3sigma3_summary.csv")

    # LaTeX table  (OS S.1.2, table:m3sigma3_empirical)
    tex = [
        r"% M2 empirical m_3/sigma^3 -- generated by "
        r"compute_empirical_m3_sigma3.py (v2)",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Empirical rolling third-moment diagnostics on"
        r" $N=252$-day windows across the three FTEI inputs, S\&P~500 /"
        r" NASDAQ / Dow Jones 2000--2024. Reported: standardised skewness"
        r" $\hat m_3/\hat\sigma^3$ and Berry--Esseen ratio"
        r" $\hat\rho_{\mathrm{BE}} = \widehat{E|X-\mu|^3}/\hat\sigma^3$."
        r" The Berry--Esseen bound of Remark~\ref{rem:berry-esseen}"
        r" is $\Delta_N \le C\,\hat\rho_{\mathrm{BE}}/\sqrt{N}$ with"
        r" $C \le 0.4748$ (Shevtsova).}",
        r"\label{tab:m3sigma3_empirical}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Index & Input & Skew median & Skew IQR &"
        r" $\hat\rho_{\mathrm{BE}}$ median & $\hat\rho_{\mathrm{BE}}$ IQR &"
        r" $\Delta_N$ upper \\",
        r"\midrule",
    ]
    for row in rows:
        tex.append(
            f"{row['Index']} & $\\mathrm{{{row['Input']}}}$ & "
            f"{_fmt(row['skew median'], 2)} & "
            f"$[{_fmt(row['skew Q25'], 2)},{_fmt(row['skew Q75'], 2)}]$ & "
            f"{_fmt(row['rho_BE median'], 2)} & "
            f"$[{_fmt(row['rho_BE Q25'], 2)},{_fmt(row['rho_BE Q75'], 2)}]$ & "
            f"{_fmt(row['Delta_N median'], 3)} \\\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    tex_path = TABLE_DIR / "table_m3sigma3.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    log.info("Wrote %s", tex_path)

    # Console summary
    print()
    print("== M2 (v2) empirical Berry--Esseen ratio rho_BE ==")
    print(f"{'Index':>10} {'Input':>10} {'skew med':>10} "
          f"{'rho_BE med':>12} {'Delta_N ub':>12}")
    for row in rows:
        print(
            f"{row['Index']:>10} {row['Input']:>10} "
            f"{row['skew median']:>10.2f} {row['rho_BE median']:>12.2f} "
            f"{row['Delta_N median']:>12.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
