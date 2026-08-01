"""
B5 — Bai-Perron post-split Local Whittle d-hat on volatility process
======================================================================
Response to Referee A M2 ("long-memory transparency").

The baseline Local Whittle estimate in the paper (§3.1 empirical
anchor) is run on the full-sample squared-return series r_t^2 and
yields d-hat ≈ 0.44--0.48 on the three US indices, placing the
process in the boundary long-memory regime.  Referee A asks whether
this memory structure is stable across the Bai-Perron 2019 break --
i.e., whether the post-2019 divergence documented in Table
subsample_endog reflects a change in the memory of the underlying
volatility process.

For each index we:
  1. Load the raw daily log-return series r_t.
  2. Split at the index's Bai-Perron 2019 break date.
  3. Run Local Whittle (Robinson 1995) on each half's transform:
       - r_t^2 (paper baseline)
       - |r_t| (robustness)
       - log|r_t| (canonical FTEI-M input)
  4. Report d-hats + asymptotic SEs + Wald p-value for d_pre = d_post.

The Whittle estimator is imported from compute_referee_response.py.
This is the *volatility-process-level* memory diagnostic; running
Whittle on the rolling FTEI series itself is an artefact of the
5-day step / 252-day window overlap and is not reported.

Output:
  results_v2/whittle_subsample/regression_whittle_subsample.csv
  results_v2/whittle_subsample/canonical_results_whittle_subsample.json
  results_v2/whittle_subsample/tables/table_whittle_subsample.tex
  results_v2/whittle_subsample/logs/run_whittle_subsample.log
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

# ----------------------------------------------------------------
# Reuse infrastructure from existing modules
# ----------------------------------------------------------------
from ftei_main_v1_2 import load_returns, INDICES
from compute_referee_response import local_whittle_d, WHITTLE_ALPHA

# ----------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------
# Volatility transforms:
#   Baseline r^2 aligns with §3.1 empirical-anchor Whittle d-hat.
#   |r|      aligns with FTEI-R1 kernel input.
#   log|r|   aligns with canonical FTEI-M kernel input.
TRANSFORMS = {
    "r_sq":     lambda r: r * r,
    "abs_r":    lambda r: np.abs(r),
    "log_abs":  lambda r: np.log(np.abs(r) + 1e-8),
}

# Bai-Perron break dates (Sprint 4 Week 3 §5.4.1, table_subsample_endog):
BAI_PERRON_BREAKS = {
    "S&P 500":          pd.Timestamp("2019-09-12"),
    "NASDAQ Composite": pd.Timestamp("2019-07-02"),
    "Dow Jones":        pd.Timestamp("2019-09-12"),
}

MIN_SAMPLE = 500  # per subsample; Whittle bias reasonable above this

OUT_DIR = (HERE.parent / "results_v2" / "whittle_subsample").resolve()
TAB_DIR = OUT_DIR / "tables"
LOG_DIR = OUT_DIR / "logs"
LOG_PATH = LOG_DIR / "run_whittle_subsample.log"


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def wald_diff(d_pre: float, se_pre: float, d_post: float, se_post: float):
    """Two-sided Wald test H0: d_pre = d_post assuming independence."""
    from scipy.stats import norm
    diff = d_pre - d_post
    se_diff = float(np.sqrt(se_pre ** 2 + se_post ** 2))
    z = diff / se_diff if se_diff > 0 else np.nan
    p = 2.0 * (1.0 - norm.cdf(abs(z))) if not np.isnan(z) else np.nan
    return float(diff), float(se_diff), float(z), float(p)


# ----------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------
def main():
    LOG_PATH.write_text("")  # truncate
    log("B5 -- Bai-Perron post-split Local Whittle d-hat on volatility process")
    log(f"Sample-splitting alpha = {WHITTLE_ALPHA}")
    log(f"Indices: {INDICES}")
    log(f"Transforms: {list(TRANSFORMS.keys())}")

    rows = []
    canonical = {}

    for idx_name in INDICES:
        break_date = BAI_PERRON_BREAKS[idx_name]
        returns, dates = load_returns(idx_name)
        dates = pd.DatetimeIndex(dates)
        pre_mask  = dates <  break_date
        post_mask = dates >= break_date
        n_pre  = int(pre_mask.sum())
        n_post = int(post_mask.sum())
        log(f"\n=== {idx_name} (break: {break_date.date()}, "
            f"n_pre={n_pre}, n_post={n_post}) ===")

        for tname, tfn in TRANSFORMS.items():
            row_common = {
                "index": idx_name, "transform": tname,
                "break_date": str(break_date.date()),
                "n_pre": n_pre, "n_post": n_post,
            }

            if n_pre < MIN_SAMPLE or n_post < MIN_SAMPLE:
                log(f"  {tname}: SKIPPED (n_pre={n_pre}, n_post={n_post})")
                rows.append({**row_common, "status": "SKIPPED"})
                continue

            x_pre  = tfn(returns[pre_mask])
            x_post = tfn(returns[post_mask])

            r_pre  = local_whittle_d(x_pre)
            r_post = local_whittle_d(x_post)

            diff, se_diff, z, p_wald = wald_diff(
                r_pre["d_hat"], r_pre["se"],
                r_post["d_hat"], r_post["se"],
            )

            log(f"  {tname:10s}  d_pre={r_pre['d_hat']:+.3f} "
                f"(SE {r_pre['se']:.3f}, m={r_pre['m']})   "
                f"d_post={r_post['d_hat']:+.3f} "
                f"(SE {r_post['se']:.3f}, m={r_post['m']})   "
                f"Wald z={z:+.2f}  p={p_wald:.3f}")

            rows.append({
                **row_common,
                "d_pre": r_pre["d_hat"], "se_pre": r_pre["se"], "m_pre": r_pre["m"],
                "d_post": r_post["d_hat"], "se_post": r_post["se"], "m_post": r_post["m"],
                "diff": diff, "se_diff": se_diff, "z": z, "p_wald": p_wald,
                "status": "OK",
            })

            key = f"{idx_name}||{tname}"
            canonical[key] = rows[-1]

    # ------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------
    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "regression_whittle_subsample.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    log(f"\n[Saved] {csv_path}")

    canonical_path = OUT_DIR / "canonical_results_whittle_subsample.json"
    canonical_path.write_text(json.dumps({
        "component": "Bai-Perron post-split Local Whittle d-hat "
                     "on volatility process",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "whittle_alpha": WHITTLE_ALPHA,
        "bai_perron_breaks": {k: str(v.date()) for k, v in BAI_PERRON_BREAKS.items()},
        "transforms": list(TRANSFORMS.keys()),
        "results": canonical,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[Saved] {canonical_path}")

    # ------------------------------------------------------------
    # LaTeX table
    # ------------------------------------------------------------
    TRANSFORM_LATEX = {
        "r_sq":    r"$r_t^{2}$",
        "abs_r":   r"$|r_t|$",
        "log_abs": r"$\log|r_t|$",
    }
    L = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{Bai--Perron post-split Local Whittle memory-parameter "
             r"estimates $\hat d$ on the volatility process.}")
    L.append(r"\label{tab:whittle_subsample}")
    L.append(r"\footnotesize")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{llcccccc}")
    L.append(r"\toprule")
    L.append(r" & & & \multicolumn{2}{c}{$\hat d_{\mathrm{pre}}$} "
             r"& \multicolumn{2}{c}{$\hat d_{\mathrm{post}}$} & \\")
    L.append(r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    L.append(r"Index & Transform & Break & Estimate & (SE) "
             r"& Estimate & (SE) & $p_{\mathrm{Wald}}$ \\")
    L.append(r"\midrule")
    for r in rows:
        if r.get("status") != "OK":
            continue
        idx = r["index"].replace("&", r"\&")
        tr = TRANSFORM_LATEX.get(r["transform"], r["transform"])
        brk = r["break_date"]
        d1, s1 = r["d_pre"], r["se_pre"]
        d2, s2 = r["d_post"], r["se_post"]
        pw = r["p_wald"]
        L.append(f"{idx} & {tr} & {brk} & "
                 f"${d1:+.3f}$ & $({s1:.3f})$ & "
                 f"${d2:+.3f}$ & $({s2:.3f})$ & "
                 f"${pw:.3f}$ \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} Local Whittle estimator of "
             r"\citet{Robinson1995} applied to the daily volatility "
             r"process (squared return $r_t^2$; absolute return $|r_t|$; "
             r"log-absolute return $\log|r_t|$) over $m=\lfloor T^{0.65}"
             r"\rfloor$ Fourier frequencies; SEs from the asymptotic "
             r"$1/(2\sqrt{m})$ variance. Bai--Perron endogenous break "
             r"dates are from Table~\ref{tab:subsample_endog}. "
             r"$p_{\mathrm{Wald}}$ is the two-sided Wald $p$-value "
             r"for $H_0: \hat d_{\mathrm{pre}} = \hat d_{\mathrm{post}}$ "
             r"assuming cross-subsample independence.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    tex_path = TAB_DIR / "table_whittle_subsample.tex"
    tex_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"[Saved] {tex_path}")

    # ------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------
    print("\n" + "=" * 80)
    print("B5 SUMMARY -- Bai-Perron post-split Local Whittle d-hat")
    print("=" * 80)
    print(f"{'Index':17s} {'Transform':10s} {'d_pre':>7s} {'d_post':>7s} "
          f"{'|diff|':>7s} {'p_Wald':>7s}  Verdict")
    print("-" * 80)
    n_stable = 0; n_total = 0
    for r in rows:
        if r.get("status") != "OK":
            continue
        n_total += 1
        stable = r["p_wald"] > 0.05
        if stable: n_stable += 1
        flag = "STABLE " if stable else "DIFFER "
        print(f"{r['index']:17s} {r['transform']:10s} "
              f"{r['d_pre']:>+7.3f} {r['d_post']:>+7.3f} "
              f"{abs(r['diff']):>7.3f} {r['p_wald']:>7.3f}  {flag}")
    print("-" * 80)
    print(f"{n_stable}/{n_total} (index, transform) cells: "
          f"p_Wald > 0.05  ->  subsample memory-structure stability")


if __name__ == "__main__":
    main()
