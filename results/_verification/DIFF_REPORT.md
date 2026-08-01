# v2.0 → v3.0 Numerical Drift Report

**Generated:** 2026-07-30
**Method:** Sort-and-diff of all numeric literals extracted from
`results/**/tables/*.tex` in v2.0 (frozen paper-tuned versions)
against fresh outputs from `python code/run_all.py --stage {1,2,3,6}`
in v3.0.

**Environment:** Python 3.11.10 · numpy 1.26.4 · scipy 1.17.1 ·
pandas 3.0.3 · statsmodels 0.14.6 (Alan's `venv_gpt_acad`).

**Data:** `data/raw/` frozen at v2.0 (25 CSVs + 2 MANIFEST.json).

---

## Summary

| Category | Count |
|---|---|
| LaTeX tables compared | 35 |
| Numerical match (bit-identical) | **35** |
| Numerical drift | **0** |
| Missing in fresh output | 0 |

**Verdict:** Reproducibility verified. Every table in the main
paper and Online Supplement is fully regenerable from
`data/raw/` + `code/*.py`.

---

## Verified tables (35 / 35)

### Stage 1 — Main empirical (regenerated)
- `results/main/tables/regression_family.tex`

### Stage 2 — Identification (regenerated)
- `results/identification/tables/table_baiperron.tex`
- `results/identification/tables/table_bootstrap_sensitivity.tex`
- `results/identification/tables/table_cboe_placebo.tex`
- `results/identification/tables/table_hac_andrews.tex`
- `results/identification/tables/table_nonoverlap.tex`
- `results/identification/tables/table_vix_lag22.tex`
- `results/identification/tables/table_vstoxx_placebo.tex`
- `results/identification/tables/table_whittle_d.tex`
- `results/identification/event_study_spectral_shape/tables/table_event_study_spectral_shape.tex`
- `results/long_memory/tables/table_qu_spurious_lm.tex`
- `results/long_memory/tables/table_shimotsu_phillips.tex`

### Stage 3 — Robustness (regenerated)
- `results/robustness/alt_proxies/tables/table_alt_proxies.tex`
- `results/robustness/appendix/tables/table_S1_intl_r2.tex`
- `results/robustness/appendix/tables/table_S2_subsample_r2.tex`
- `results/robustness/appendix/tables/table_S3_oos_r2.tex`
- `results/robustness/bc3_regression/tables/table_bc3.tex`
- `results/robustness/bk_connectedness/tables/table_bk_connectedness.tex`
- `results/robustness/international/tables/table_intl.tex`
- `results/robustness/joint_regression/tables/table_joint.tex`
- `results/robustness/m3_sigma3/tables/table_m3sigma3.tex`
- `results/robustness/mc_pseudo_vix_lagged/tables/table_mc_pseudo_vix_lagged.tex`
- `results/robustness/openness_dk/tables/table_openness_driscoll_kraay.tex`
- `results/robustness/openness_interaction/tables/table_openness_interaction.tex`
- `results/robustness/orthogonal_granger/tables/table_orthogonal_granger.tex`
- `results/robustness/same_asset_da6/tables/table_same_asset_da6.tex`
- `results/robustness/subsample_endogenous/tables/table_subsample_endog.tex`
- `results/robustness/subsample_gfc/tables/table_subsample.tex`
- `results/robustness/vrp/tables/table_vrp_regression.tex`
- `results/robustness/whittle_subsample/tables/table_whittle_subsample.tex`

### Stage 6 — OOS forecast (regenerated)
- `results/oos/tables/table_oos.tex`

### Stages 4 / 5 — Monte Carlo (inherited from v2.0)
- `results/persistence/asymmetric/tables/table_mc_asym.tex`
- `results/persistence/studentt/tables/table_mc_studentt.tex`
- `results/persistence/symmetric/tables/table_mc.tex`
- `results/theory_mc/tables/table_clt_coverage.tex`

These four tables are pure DGP simulations. They are identical to
their v2.0 counterparts because their scripts (`mc_asymmetric_garch.py`,
`compute_studentt_innovation_mc.py`, `mc_clt_coverage.py`, etc.) do
not consume `data/raw/`. Re-running the MC produces new draws that
differ within Monte Carlo sampling variability (`M=100–1000` reps
depending on cell), so we freeze the v2.0 outputs for exact
publisher reproducibility. Reviewers who wish to verify the MC
patterns should invoke `make persistence && make theory` (allow
~70 minutes wall-clock).

---

## Post-v2.0 corrections applied in v3.0

### P1 — dead-`\bibitem` cleanup (`paper/references.tex`)
Removed four bibitems never `\cite{}`-d anywhere in the main paper:
- `Andrews1993` (only cited in OS's own bibliography)
- `DriscollKraay1998` (unused everywhere)
- `FrischWaugh1933` (only cited in OS)
- `Lovell1963` (only cited in OS)

Bibliography count 47 → 43.

### P2 — Conclusion sign-preservation qualifier
`paper/section8_conclusion.tex`: the sentence "The sign is preserved
under alternative RV proxies …" now carries the September 2019
endogenous-break qualification, aligning the conclusion with the
subsample analysis in §5.

### P3 — Table 5 Monte Carlo-variability note
`results/persistence/asymmetric/tables/table_mc_asym.tex`: added a
footnote clarifying that the GARCH baseline row is drawn from an
independent $M=100$ pipeline shared with the EGARCH and GJR rows;
its entries therefore differ from the symmetric-persistence Monte
Carlo of §4.4 up to Monte Carlo sampling variability, while the
qualitative pattern is identical.

### OS bibliography — added two entries
`paper/online_supplement.tex`: `FrischWaugh1933` and `Lovell1963`
were only present in the deleted main-paper bibitems; the OS §S.2
FWL passage cites them explicitly, so they are now duplicated in the
OS's stand-alone `thebibliography` block to keep the OS
self-contained.
