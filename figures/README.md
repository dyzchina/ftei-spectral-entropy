# Figures — Manuscript Order Index

**Paper**: A Spectral-Entropy Diagnostic of Volatility in the Frequency Domain: Asymptotic Theory and Evidence from Equity Markets
**Authors**: Hongjun Gou (ICBC) · Yongjun Hua (Chongqing University)
**Target Journal**: Econometrica
**Submission version**: v2.0 (2026-07-30)

---

## Disclosure

Four figures from this folder are embedded in the main manuscript
`paper/ftei_econometrica.pdf` (manuscript-numbered Figure 1 through
Figure 4, see mapping below). The remaining 17 files are
reproducibility artefacts produced by the pipeline scripts in
`../code/`, provided as Supplementary Figures per journal
convention. The Online Supplement `paper/online_supplement.pdf`
remains table-only.

## Main-manuscript figure map

| Main-paper # | File in this folder | Cited from |
|---|---|---|
| **Figure 1** | `Fig02_ftei_M_main.png` | §2 The FTEI Family (end) |
| **Figure 2** | `Fig03_beta_vix_family.png` | §5.2 Main Regression (after Table 1) |
| **Figure 3** | `Fig07_mc_panelB_sensitivity.png` | §5.4 Persistence Channel (after Table 4) |
| **Figure 4** | `FigS01_beta_vix_subsample.png` | §6.1.2 GFC subsample (after Table 8) |

Figures are ordered by pipeline / manuscript-section association: main-paper-associated figures first (Fig 1–9), Online-Supplement-associated figures next (Fig S.1–S.12).

---

## Main-paper-associated figures (Fig 1 – Fig 9)

| # | Filename | Source (`results/…`) | Association | Content |
|---|---|---|---|---|
| 1 | `Fig01_ftei_family_comparison.png` | `main/figures/` | §2 FTEI Family | Time-series overlay of $\FTEIM$ / $\FTEIRa$ / $\FTEIRb$ |
| 2 | `Fig02_ftei_M_main.png` | `main/figures/` | §2 FTEI Family | Canonical $\FTEIM$ trajectory, S&P 500 2000–2024 |
| 3 | `Fig03_beta_vix_family.png` | `main/figures/` | §5.2 Main Regression | $\hat\beta_{\VIX}$ point estimates, FTEI-family × 3 indices |
| 4 | `Fig04_ftei_r1_main.png` | `robustness/figures/` | §6 Robustness | $\FTEIRa$ (absolute-return input) trajectory |
| 5 | `Fig05_ftei_r2_main.png` | `robustness/figures/` | §6 Robustness | $\FTEIRb$ (squared-return input) trajectory |
| 6 | `Fig06_mc_panelA_beta_vix_hist.png` | `persistence/symmetric/figures/` | §5.4 Persistence | MC histogram of $\hat\beta_{\VIX}$, symmetric GARCH grid |
| 7 | `Fig07_mc_panelB_sensitivity.png` | `persistence/symmetric/figures/` | §5.4 Persistence | Dose-response of neg-fraction to persistence $\alpha+\beta$ |
| 8 | `Fig08_mc_v2_panelA_beta_vix_hist.png` | `persistence/symmetric/figures/` | §5.4 Persistence | MC-v2 histogram (backward-looking pseudo-VIX variant) |
| 9 | `Fig09_mc_v2_panelB_sensitivity.png` | `persistence/symmetric/figures/` | §5.4 Persistence | MC-v2 dose-response curve |

## Online-Supplement-associated figures (Fig S.1 – Fig S.12)

| # | Filename | Source (`results/…`) | Association | Content |
|---|---|---|---|---|
| S.1 | `FigS01_beta_vix_subsample.png` | `robustness/subsample_gfc/figures/` | §S.4 Subsample | Pre / post 2008-GFC $\hat\beta_{\VIX}$ split |
| S.2 | `FigS02_beta_vix_intl.png` | `robustness/international/figures/` | §S.4 International | Five open-capital-account markets, $\hat\beta_{\VIX}$ under $\FTEIRb$ |
| S.3 | `FigS03_qqplot_garch_med_n252.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, medium-persistence GARCH, $n=252$ |
| S.4 | `FigS04_qqplot_garch_med_n504.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, medium-persistence GARCH, $n=504$ |
| S.5 | `FigS05_qqplot_arfima_d05_n252.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, ARFIMA-lv $d=0.05$, $n=252$ |
| S.6 | `FigS06_qqplot_arfima_d05_n504.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, ARFIMA-lv $d=0.05$, $n=504$ |
| S.7 | `FigS07_qqplot_arfima_d10_n252.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, ARFIMA-lv $d=0.10$, $n=252$ |
| S.8 | `FigS08_qqplot_arfima_d10_n504.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, ARFIMA-lv $d=0.10$, $n=504$ |
| S.9 | `FigS09_qqplot_arfima_d15_n252.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, ARFIMA-lv $d=0.15$, $n=252$ |
| S.10 | `FigS10_qqplot_arfima_d15_n504.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, ARFIMA-lv $d=0.15$, $n=504$ |
| S.11 | `FigS11_qqplot_tvgarch_n252.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, TV-GARCH, $n=252$ |
| S.12 | `FigS12_qqplot_tvgarch_n504.png` | `theory_mc/figures/` | §S.1 CLT diagnostics | Wald pivot QQ-plot, TV-GARCH, $n=504$ |

---

## Notes for the editor

- All 21 figures at 300 dpi PNG, colour-blind-safe palette (viridis / Set2).
- Reproducible via `make -C .. results/` from the top-level `submission_v2_0/` directory.
- Should the journal request PDF vector formats, source scripts under `../code/` can regenerate every figure via matplotlib `savefig(..., format='pdf')`.
