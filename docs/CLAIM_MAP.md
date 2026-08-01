# CLAIM_MAP — 主轴 Claim × Data × Table 完整追溯

> **File version**: v1.0 (2026-07-27)
> **Purpose**: Enumerate every claim in the frozen anchor (Title + Abstract + §1)
> and trace it to (i) the exact data source, (ii) the specific table/figure,
> (iii) the reproducing script, and (iv) the data layer per the three-tier
> principle. Any regenerated section (§2–§8, appendices, OS, AOM) must
> only make claims listed here.

## Data-tier principle (Alan 博士 signoff 2026-07-27)

| Tier | Definition |
|------|-----------|
| **L1** | Real primary data → direct empirical estimation |
| **L2** | Real proxy for unavailable primary data → intermediate empirical estimation, with explicit disclosure |
| **L3** | No primary data and no proxy → *evidence-based* theoretical simulation (Monte Carlo grounded in canonical DGP) |

---

## Anchor claims → assets

### Theoretical claims (T-series)

| # | Claim | Tier | Reproducing script | Result table / figure |
|---|-------|------|--------------------|----------------------|
| **T1** | CLT under 3 regimes: α-mixing (Thm 2), Fox–Taqqu Gaussian long-memory (Thm 3), Dahlhaus local-stationarity (Thm 4) | L3 | `code/mc_clt_coverage.py`, `code/ftei_montecarlo.py`, `code/ftei_montecarlo_v2.py` | `results/theory_mc/` — 10 DGP × n cells; Wald coverage 93.6–96.8% |
| **T2** | BC3 three-term bias correction (MM + Jackson + data-adaptive DG); nominal Wald coverage | L3 | `code/bc3_adaptive_algorithm1.py`, `code/compute_bc3_regression.py` | `results/robustness/bc3_regression/` and `results/theory_mc/` |
| **T3** | Berry–Esseen refinement in α-mixing regime (Rio 2000) | L3 | `code/mc_clt_coverage.py` (GARCH(1,1) m₃/σ³ ∈ {39, 40, 42} calibration) | `results/theory_mc/` — Berry–Esseen numerical calibration |
| **T4** | Invariance failure of naïve baseline: `FTEI(ar+b) = FTEI(r)` | — (pure math lemma) | none required | Remark~\ref{rem:invariance} in §2 |
| **T5** | log-volatility is the canonical input on *a priori* grounds paralleling EGARCH + HAR-log-RV | — (a priori argument) | none required | §2 discussion citing Nelson 1991 + Corsi 2009 + ABD 2007 |

### Empirical claims (E-series)

| # | Claim | Tier | Reproducing script | Result table / figure |
|---|-------|------|--------------------|----------------------|
| **E1** | Quarter-century daily US equity data → robust negative FTEI–VIX co-movement | **L1** | `code/ftei_main.py`, `code/ftei_variants.py`, `code/regen_beta_vix_family.py` | `results/main/` — Table 1 (main regression, FTEI-M/R1/R2 × 3 US indices); Figure 1 (3-panel) |
| **E2** | Preserved under alternative realized-volatility proxies | **L2** (OHLC, no TAQ) | `code/compute_alt_proxies.py` | `results/robustness/alt_proxies/` — YZ + GK Table |
| **E3** | Preserved under cross-asset placebos | **L1** | `code/compute_referee_response.py` (module C), `code/download_placebo_data.py` | `results/identification/tables/table_cboe_placebo.tex` + `regression_cboe_placebo.csv` |
| **E4** | Preserved under endogenous Bai–Perron 2019 break preceding pandemic | **L1** | `code/ftei_subsample_endogenous.py`, `code/ftei_subsample.py` (2008 GFC control) | `results/robustness/subsample_endogenous/` + `results/robustness/subsample_gfc/` |
| **E5** | **Null** OOS gain over HAR-RV forecaster (honest disclosure) | **L1** | `code/oos_forecast_family.py`, `code/oos_forecast_har.py` | `results/oos/` — OOS RMSE / MAE / MZ regression |

### Positioning claims (P-series)

| # | Claim | Tier | Reproducing script | Result table / figure |
|---|-------|------|--------------------|----------------------|
| **P1** | Rule out two most obvious identification threats: (a) vol-on-vol circularity, (b) mechanical overlap | **L1** | `code/compute_referee_response.py` (module B + C) | `results/identification/tables/table_vix_lag22.tex` (module B) + `table_cboe_placebo.tex` (module C) |
| **P2** | Isolates spectral **shape**, not volatility level | — (conceptual; supported by T4 + E5) | none direct | §2 invariance + §5.4 persistence channel |

---

## Data-source inventory (25 datasets in `data/raw/`)

### Layer 1 real data (25 datasets)

| Group | Ticker | Source | File | First obs | Used for |
|-------|--------|--------|------|-----------|----------|
| US equity (3) | ^GSPC / ^IXIC / ^DJI | Yahoo | `GSPC.csv` / `IXIC.csv` / `DJI.csv` | 2000-01-03 | E1, E2, E4, E5, P1, P2 |
| International (6) | ^GDAXI / ^FTSE / ^FCHI / ^N225 / ^HSI / 000001.SS | Yahoo | 6 files | 2000-01-03+ | §S.4 international robustness |
| Cross-asset (4) | GC=F / CL=F / DX-Y.NYB / TLT | Yahoo | 4 files | 2000-01-03+ | controls |
| **CBOE placebo (3)** | **OVXCLS / GVZCLS / EVZCLS** | **FRED** (2026-07-27 persisted) | 3 files | 2007-05-10 to 2008-06-03 | **E3, P1** |
| FRED macro/rates (9) | VIXCLS / DGS10 / DGS2 / T10Y2Y / BAA / AAA / DFF / CPIAUCSL / UNRATE | FRED | 9 files | 2000-01-03+ | E1 (VIX) + controls |

Provenance: `data/raw/MANIFEST.json` (22 datasets, md5-fingerprinted) + `data/raw/MANIFEST_placebo.json` (3 CBOE placebos, md5-fingerprinted).

### Layer 2 proxy (OHLC → 5-min RV substitute)

Absent TAQ tick-level data, we adopt Yang–Zhang and Garman–Klass OHLC-based volatility estimators as high-frequency proxies. This is disclosed in §6.2. Both estimators use the same GSPC / IXIC / DJI raw files as E1; no new data is required.

### Layer 3 evidence-based simulation

| Simulation | DGP grounding | Purpose |
|-----------|--------------|---------|
| GARCH(1,1) symmetric | Bollerslev 1986 (canonical) | T1 α-mixing CLT; persistence channel |
| ARFIMA-lv with d ∈ [0.05, 0.15] | Fox–Taqqu 1987 + HMS 2005 | T1 Fox–Taqqu long-memory CLT |
| TV-GARCH (locally stationary) | Dahlhaus 2000 | T1 local-stationarity CLT |
| EGARCH + GJR asymmetric | Nelson 1991 + Glosten et al. 1993 | asymmetric persistence robustness |
| GARCH(1,1) with Student-t | Bollerslev 1987 | fat-tail persistence check |
| GARCH(1,1) m₃/σ³ | Rio 2000 Berry–Esseen constants | T3 numerical calibration |

All L3 simulations use published DGPs from canonical econometrics literature. Every seed is fixed and recorded in the script header; every MC sample size and grid is documented in `results/theory_mc/logs/` and `results/persistence/*/logs/`.

---

## Verification checklist (before v1.0 submission)

- [ ] All 12 anchor claims have a non-empty (script × table) pair
- [ ] All L1 empirical results reproduce from the 27 files in `data/raw/`
- [ ] All L2 proxy results reference the explicit disclosure paragraph in §6.2
- [ ] All L3 simulations disclose DGP citation + seed in the caption
- [ ] `run_all.py` from `data/raw/` → `results/` → LaTeX build completes green
- [ ] No claim outside this map appears in any regenerated section
