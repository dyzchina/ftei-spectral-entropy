# Pipeline Map — v2.0

**One page, one table.** Every table / figure / claim in the paper
traces back through this map to (a) the script that generated it and
(b) the data or MC configuration it uses.

| ID | Claim (main axis or downstream) | Type | Table / label | Script | Input |
|---|---|---|---|---|---|
| C1 | FTEI as spectral entropy | Definition (§2) | eq. 3 | — | — |
| C2a | Consistency of $\hat H_N$ | Theorem 1 | — | `mc_clt_coverage.py` | GARCH(1,1) grid |
| C2b | $\alpha$-mixing CLT | Theorem 2 | — | `mc_clt_coverage.py` | Simulated α-mixing DGP |
| C2c | Fox–Taqqu long-memory CLT | Theorem 3 | — | `mc_clt_coverage.py` | ARFIMA-lv d∈{0.05, 0.15} |
| C2d | Dahlhaus locally-stationary CLT | Theorem 4 | — | `mc_clt_coverage.py` | TV-GARCH |
| C3 | BC3 attains 92–97% Wald coverage | Prop 2 + Thm 5 | Table 1 (main) | `mc_clt_coverage.py` + `compute_bc3_regression.py` | 10-cell (DGP × n) grid |
| C4 | Invariance identifies FTEI-M canonical | Remark 1 (§2) | — | analytic | analytic |
| C5 | Negative $\hat\beta_{\text{vix}}$ | Empirical (§5.2) | Table `tab:ftei_family` | `ftei_main.py` + `regen_beta_vix_family.py` | GSPC + IXIC + DJI × VIXCLS 2000-2024 |
| C6a | Alt RV proxies (YZ, GK) preserve sign | §S.4.altproxies | Table `tab:alt_proxies` | `compute_alt_proxies.py` | GSPC + IXIC + DJI (OHLC) |
| C6b | Cross-asset placebo | §S.4.cboe_placebo + §5.3 | Table `tab:cboe_placebo` | `compute_referee_response.py` | OVXCLS, GVZCLS, EVZCLS |
| C6c | 2019 endogenous break preserves | §5.7.1 | Table `tab:subsample_endog` | `ftei_subsample_endogenous.py` | pre/post-2019-09-12 split |
| C6d | 2008 GFC exogenous subsample | §5.7.2 | Table `tab:subsample` | `ftei_subsample.py` + `regen_table_subsample.py` | pre/post-2008-09-15 split |
| C6e | Bootstrap CI 9/9 exclude zero | §S.4.bootstrap | Table `tab:bootstrap_sensitivity` | `compute_bootstrap_sensitivity.py` | Politis–Romano $\bar b \in \{3,5,10\}$, 999 reps |
| C7a | OOS null vs HAR-RV | §7 | Table `tab:oos` | `oos_forecast_har.py` + `oos_forecast_family.py` | 2010-2024 rolling forecasts |
| C7b | Pure-forward VIX+22 sharpens | §5.3 + §S.4.vix_lag22 | Table `tab:vix_lag22` | `compute_referee_response.py` | $\VIX_{t+22}$ pure-forward |
| C8a | Persistence-channel MC (symmetric) | §5.4 | Table `tab:mc` | `ftei_main.py` MC section | GARCH(1,1), $\alpha+\beta \in \{0.90, 0.98, 0.995\}$ |
| C8b | Persistence-channel MC (asymmetric) | §5.4 | Table `tab:mc_asym` | `mc_asymmetric_garch.py` | EGARCH + GJR |
| C8c | Persistence-channel MC (Student-$t$) | §5.4 | Table `tab:mc_studentt` | `compute_studentt_innovation_mc.py` | GARCH + Student-$t_\nu$, $\nu \in \{5,7,10\}$ |
| C8d | Backward-looking pseudo-VIX MC | §5.4 + §S.4.mc_lagged_pvix | Table `tab:mc_pseudo_vix_lagged` | `compute_mc_pseudo_vix_lagged.py` | AR(1)-log-heteroskedastic pvix, $\le t{-}1$ |
| C9a | Same-asset gold placebo (DA-6) | §5.3 + §S.4.same_asset_da6 | Table `tab:same_asset_da6` | `compute_same_asset_da6.py` | FTEI(gold) on GVZ |
| C9b | Empirical Berry–Esseen | §3.5 + §S.1.m3sigma3 | Table `tab:m3sigma3_empirical` | `compute_empirical_m3_sigma3.py` | GSPC+IXIC+DJI, three FTEI kernels |
| C9c | Event-study exogenous spectral shock | §3.4 Rem tautology + §S.4.event_study | Table `tab:event_study_spectral_shape` | `compute_event_study_spectral_shape.py` | Decimalisation 2001 + Reg NMS 2007 |
| C9d | VRP null full-sample | §5.3 + §S.4.vrp | Table `tab:vrp_regression` | `compute_vrp_regression.py` | $\VRP_{t,t+21}$ = $\VIX_t^2/12 - \RV_{t,t+21}$ |
| C10a | International FTEI–VIX (5 markets) | §S.4 + §S.5 | Table `tab:intl` | `ftei_crosscountry.py` | FCHI, FTSE, GDAXI, HSI, N225 |
| C10b | Openness × VIX FE interaction | §S.4.opennessR2 | Table `tab:openness_interaction` | `panel_openness_interaction.py` | 6 international markets |
| C10c | Driscoll–Kraay CSD-robust | §S.4.opennessR2_DK | Table `tab:openness_driscoll_kraay` | `compute_openness_driscoll_kraay.py` | same as C10b |
| C11a | Local Whittle $\hat d$ | §S.4.whittle_d | Table `tab:whittle_d` | `compute_referee_response.py` | GSPC + IXIC + DJI logvol |
| C11b | Exact-form local Whittle | §S.4.shimotsu_phillips | Table `tab:shimotsu_phillips` | `compute_shimotsu_phillips_exact_lw.py` | same |
| C11c | Spurious LM diagnostic | §S.4.qu_spurious_lm | Table `tab:qu_spurious_lm` | `compute_qu_spurious_lm_test.py` | same |
| C11d | Post-break subsample Whittle | §S.4.whittle_subsample | Table `tab:whittle_subsample` | `compute_whittle_subsample.py` | 2019-09-12 split |
| C12a | SUR / panel FE joint | §S.4.joint | Table `tab:joint` | `compute_joint_regression.py` | 3-index panel |
| C12b | Baruník–Krehlík spillover | §S.4.bk_connectedness | Table `tab:bk_connectedness` | `compute_bk_connectedness.py` | 3-index panel |
| C12c | Orthogonalized Granger | §S.4.orth_granger + §5.3 | Table `tab:orthogonal_granger` | `compute_orthogonal_granger.py` | conditional on VIX |
| C12d | HAC bandwidth diagnostics | §S.4.hac_diag | Table `tab:hac_andrews` + `tab:nonoverlap` | `compute_hac_andrews.py` | Andrews (1993) plug-in |
| Appendix R² | Robustness R² tables (intl + subsample + OOS) | Appendix (main paper) | Tables `tab:S1_intl_r2`, `tab:S2_subsample_r2`, `tab:S3_oos_r2` | `appendix_r2_replication.py` | All the above |

## What is NOT in v2.0

* No Tier II (proxy) evidence. The three-tier rule stated in
  `README.md` was tested against every abstract / §1 claim; each
  reduces to a Tier I (real data) or Tier III (principled MC)
  chain. No mediator variable was needed.

* No planned-but-not-shipped table. Every `\ref{tab:*}` or
  `\ref{sec:*}` in the paper resolves to a real `.tex` file under
  `results/**/tables/` or to a real §S.* subsection.
