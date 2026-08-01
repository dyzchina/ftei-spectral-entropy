"""
regen_table_subsample.py
========================
Sprint 3 / Day 3 PM — Regenerate `table_subsample.tex` with all three
FTEI specifications (R2 canonical + M, R1 robustness) using the
already-computed regressions in `canonical_results_subsample.json`.

Adds Wald equality tests for R2 and R1 (the JSON only stored the M
Wald result). The Wald z-stat and two-sided p-value use the same
independence assumption as the M-based test:
    z = (beta_post - beta_pre) / sqrt(se_post^2 + se_pre^2)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IN_JSON = ROOT / "results_v2" / "subsample" / "tables" / "canonical_results_subsample.json"
OUT_TEX = ROOT / "results_v2" / "subsample" / "tables" / "table_subsample.tex"

INDICES = ["S&P 500", "NASDAQ Composite", "Dow Jones"]
SPEC_ORDER = ["FTEI-R2", "FTEI-M", "FTEI-R1"]  # canonical first
SPEC_LATEX = {
    "FTEI-R2": r"\FTEIRb",
    "FTEI-M":  r"\FTEIM",
    "FTEI-R1": r"\FTEIRa",
}
SPEC_ROLE = {
    "FTEI-R2": r"canonical, input $= r_t^2$",
    "FTEI-M":  r"robustness, input $= \log|r_t|$",
    "FTEI-R1": r"robustness, input $= |r_t|$",
}


def stars(p: float) -> str:
    if p < 0.01:  return "^{***}"
    if p < 0.05:  return "^{**}"
    if p < 0.10:  return "^{*}"
    return ""


def wald(pre: dict, post: dict) -> tuple[float, float, float]:
    diff = post["beta_vix"] - pre["beta_vix"]
    se = float(np.sqrt(post["se_vix"] ** 2 + pre["se_vix"] ** 2))
    z = diff / se
    p_two = 2 * (1 - norm.cdf(abs(z)))
    return diff, z, p_two


def main():
    with IN_JSON.open("r", encoding="utf-8") as f:
        d = json.load(f)
    results = d["results"]  # keyed by "period||spec||index"

    L: list[str] = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{Subsample robustness: Pre-2008 vs Post-2008 "
             r"$\hat\beta_{\VIX}$ estimates. The canonical $\FTEIRb$ panel "
             r"is reported first; the $\FTEIM$ and $\FTEIRa$ panels are "
             r"robustness cross-checks.}")
    L.append(r"\label{tab:subsample}")
    L.append(r"\small")
    L.append(r"\begin{tabular}{lccccc}")
    L.append(r"\toprule")
    L.append(r"Index & Pre-2008 & Post-2008 & $\Delta\beta$ & Wald $z$ & Wald $p$ \\")
    L.append(r"      & $\hat\beta_{\VIX}$ & $\hat\beta_{\VIX}$ & & & (two-sided) \\")

    for panel_letter, spec in zip("ABC", SPEC_ORDER):
        L.append(r"\midrule")
        L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{Panel {panel_letter}: "
                 f"{SPEC_LATEX[spec]} ({SPEC_ROLE[spec]})}}}} \\\\")
        L.append(r"\midrule")
        for idx in INDICES:
            pre_key = f"Pre-2008||{spec}||{idx}"
            post_key = f"Post-2008||{spec}||{idx}"
            pre = results[pre_key]["regression"]
            post = results[post_key]["regression"]
            diff, z, p_two = wald(pre, post)
            L.append(
                f"{idx} & "
                f"${pre['beta_vix']:+.5f}{stars(pre['p_vix'])}$\\;$({pre['se_vix']:.5f})$ & "
                f"${post['beta_vix']:+.5f}{stars(post['p_vix'])}$\\;$({post['se_vix']:.5f})$ & "
                f"${diff:+.5f}$ & "
                f"${z:+.2f}$ & "
                f"${p_two:.3f}$ \\\\"
            )
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} Sub-periods: 2000-01-03 to 2008-08-31 "
             r"(Pre-2008) and 2008-10-01 to 2024-12-30 (Post-2008); the "
             r"intervening month is treated as a transition and excluded. "
             r"HAC standard errors (Newey--West, lag $=5$) in parentheses "
             r"beside each point estimate. $^{*}p<0.10$, $^{**}p<0.05$, "
             r"$^{***}p<0.01$. The Wald test on $\Delta\beta = "
             r"\hat\beta_{\VIX}^{\text{post}}-\hat\beta_{\VIX}^{\text{pre}}$ "
             r"treats the two sub-sample estimators as independent. Under "
             r"the canonical $\FTEIRb$ spec (Panel~A), the $\hat\beta_{\VIX}$ "
             r"estimates are more homogeneous across sub-periods than under "
             r"$\FTEIM$ (Panel~B), consistent with $\FTEIRb$'s greater "
             r"structural stability across the 2008 regime shift.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    L.append("")

    OUT_TEX.write_text("\n".join(L), encoding="utf-8")
    print(f"[Wrote] {OUT_TEX}")

    # Also print a quick console summary
    print("\nQuick view of R2 (canonical) Wald tests:")
    for idx in INDICES:
        pre = results[f"Pre-2008||FTEI-R2||{idx}"]["regression"]
        post = results[f"Post-2008||FTEI-R2||{idx}"]["regression"]
        diff, z, p_two = wald(pre, post)
        print(f"  {idx:20s}  pre b={pre['beta_vix']:+.5f}  "
              f"post b={post['beta_vix']:+.5f}  Δ={diff:+.5f}  z={z:+.2f}  p={p_two:.3f}")


if __name__ == "__main__":
    main()
