# Tables — Manuscript Order Index

**Paper**: A Spectral-Entropy Diagnostic of Volatility in the Frequency Domain: Asymptotic Theory and Evidence from Equity Markets
**Authors**: Hongjun Gou (ICBC) · Yongjun Hua (Chongqing University)
**Target Journal**: Econometrica
**Submission version**: v2.0 (2026-07-30)

This folder collects **every table cited in the manuscript**, renamed and re-ordered by first appearance. Filenames are frozen; source of truth lives in `../results/<experiment>/tables/<name>.tex` and is reproducible via `../Makefile`.

---

## Main-paper tables (Table 1 – Table 12)

| # | Filename | Source (`results/…`) | First cited in | Purpose |
|---|---|---|---|---|
| 1 | `Table01_ftei_family.tex` | `main/tables/regression_family.tex` | §5.2 Main Regression | 9-column FTEI-family × VIX baseline regression |
| 2 | `Table02_cboe_placebo.tex` | `identification/tables/table_cboe_placebo.tex` | §5.3 Identification | Cross-asset placebo (OVX / GVZ / EVZ) |
| 3 | `Table03_vix_lag22.tex` | `identification/tables/table_vix_lag22.tex` | §5.3 Identification | Pure-forward VIX_{t+22} test |
| 4 | `Table04_mc_symmetric.tex` | `persistence/symmetric/tables/table_mc.tex` | §5.4 Persistence Channel | Symmetric GARCH(1,1) MC |
| 5 | `Table05_mc_asymmetric.tex` | `persistence/asymmetric/tables/table_mc_asym.tex` | §5.4 Persistence Channel | EGARCH / GJR-GARCH MC |
| 6 | `Table06_mc_studentt.tex` | `persistence/studentt/tables/table_mc_studentt.tex` | §5.4 Persistence Channel | Student-t innovation MC |
| 7 | `Table07_subsample_endog.tex` | `robustness/subsample_endogenous/tables/table_subsample_endog.tex` | §6 Robustness | Bai–Perron endogenous 2019 break |
| 8 | `Table08_subsample_gfc.tex` | `robustness/subsample_gfc/tables/table_subsample.tex` | §6 Robustness | 2008 GFC exogenous subsample |
| 9 | `Table09_alt_proxies.tex` | `robustness/alt_proxies/tables/table_alt_proxies.tex` | §6 Robustness | Yang–Zhang / Garman–Klass alternative RV proxies |
| 10 | `Table10_hac_andrews.tex` | `identification/tables/table_hac_andrews.tex` | §6 Robustness | Andrews (1993) plug-in HAC / Bartlett vs QS |
| 11 | `Table11_bc3_regression.tex` | `robustness/bc3_regression/tables/table_bc3.tex` | §6 Robustness | BC3-corrected canonical regression |
| 12 | `Table12_oos.tex` | `oos/tables/table_oos.tex` | §7 OOS Forecast | HAR-RV out-of-sample horse race |

## Online Supplement tables (Table S.1 – Table S.13)

| # | Filename | Source (`results/…`) | First cited in | Purpose |
|---|---|---|---|---|
| S.1 | `TableS01_m3sigma3.tex` | `robustness/m3_sigma3/tables/table_m3sigma3.tex` | §S.1 Berry–Esseen | Empirical $\hat\rho_{BE}$ diagnostic |
| S.2 | `TableS02_bc3_regression.tex` | `robustness/bc3_regression/tables/table_bc3.tex` | §S.2 BC3 sensitivity | (mirror of Table 11) |
| S.3 | `TableS03_mc_studentt.tex` | `persistence/studentt/tables/table_mc_studentt.tex` | §S.3 Extended MC | (mirror of Table 6) |
| S.4 | `TableS04_bootstrap_sensitivity.tex` | `identification/tables/table_bootstrap_sensitivity.tex` | §S.4.1 Bootstrap | Politis–Romano block sensitivity |
| S.5 | `TableS05_alt_proxies.tex` | `robustness/alt_proxies/tables/table_alt_proxies.tex` | §S.4 Additional | (mirror of Table 9) |
| S.6 | `TableS06_cboe_placebo.tex` | `identification/tables/table_cboe_placebo.tex` | §S.4 Additional | (mirror of Table 2) |
| S.7 | `TableS07_vix_lag22.tex` | `identification/tables/table_vix_lag22.tex` | §S.4 Additional | (mirror of Table 3) |
| S.8 | `TableS08_whittle_d.tex` | `identification/tables/table_whittle_d.tex` | §S.4 Whittle-d̂ | Local Whittle memory estimator |
| S.9 | `TableS09_oos.tex` | `oos/tables/table_oos.tex` | §S.4 OOS extended | (mirror of Table 12) |
| S.10 | `TableS10_orthogonal_granger.tex` | `robustness/orthogonal_granger/tables/table_orthogonal_granger.tex` | §S.4 Granger | Orthogonalized Granger causality |
| S.11 | `TableS11_same_asset_da6.tex` | `robustness/same_asset_da6/tables/table_same_asset_da6.tex` | §S.4 DA-6 | Same-asset gold-futures placebo |
| S.12 | `TableS12_mc_pseudo_vix_lagged.tex` | `robustness/mc_pseudo_vix_lagged/tables/table_mc_pseudo_vix_lagged.tex` | §S.4 MC lagged | Backward-looking pseudo-VIX MC |
| S.13 | `TableS13_event_study.tex` | `identification/event_study_spectral_shape/tables/table_event_study_spectral_shape.tex` | §S.4 Event study | Decimalisation / Reg-NMS spectral-shape event study |

---

## Notes for the editor

- Tables labelled `(mirror of Table X)` are literal file-level duplicates of a main-paper table, re-cited in the Online Supplement per Econometrica convention. The source `.tex` is identical; only the display filename is renamed for reviewer navigation.
- Two additional in-source tables in the Online Supplement (`\begin{table}[H] … \end{table}` blocks at OS L587 and L632) are typeset inline and are not standalone `.tex` files.
- All tables are reproducible via `make -C .. results/` from the top-level `submission_v2_0/` directory.
