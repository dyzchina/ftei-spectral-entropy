# FTEI × Econometrica — Reproducibility Package v3.0

**Paper:** *A Spectral-Entropy Diagnostic of Volatility in the Frequency Domain: Asymptotic Theory and Evidence from Equity Markets*

**Authors:** Hongjun Gou (ICBC Beijing) · Yongjun Hua (Chongqing University, corresponding)

**Target journal:** Econometrica

**Package status:** Submission-ready (2026-07-30).
Main paper 40 pp; Online Supplement 21 pp; xelatex passes with 0
undefined references, 0 undefined citations, 0 hard errors.

---

## What is new in v3.0

v3.0 is the **verified-reproducibility refresh** of v2.0.
Every empirical stage was re-executed end-to-end from `data/raw/`
using the pinned Python environment listed below and the resulting
LaTeX tables were compared, cell by cell, against v2.0. The
comparison outcome is documented in
`results/_verification/DIFF_REPORT.md`:

* **Empirical Stages 1 / 2 / 3 / 6 re-ran on Alan's laptop on
  2026-07-30**, producing **35 / 35 LaTeX tables with zero numerical
  drift** against v2.0. The paper-tuned formatting of each table
  (three-part-table wrappers, HAC cross-references, footnotes) is
  preserved bit-for-bit from v2.0 because the underlying numbers
  match.
* **Monte Carlo Stages 4 / 5** (persistence + three-regime CLT
  coverage) are inherited verbatim from v2.0. They are purely
  DGP-simulated, do not consume `data/raw/`, and their outputs are
  therefore invariant to Alan's re-run; freezing them is the
  scientifically honest choice.
* **P1 / P2 / P3 fixes applied post-v2.0 are included:** four dead
  `\bibitem` entries removed from `paper/references.tex`; §7
  Conclusion sign-preservation statement now carries the 2019
  endogenous-break qualifier; Table 5 has an explicit Monte-Carlo
  variability note tying the GARCH baseline row to the independent
  $M=100$ EGARCH/GJR draw.
* **OS bibliography** re-audited: `FrischWaugh1933` and `Lovell1963`
  added to the OS in-line `thebibliography` so §S.2's FWL citation
  no longer traps on an undefined key.

The frozen **main axis** (title + abstract + §1 Introduction in
`paper/00_anchor_frozen.tex`) is bit-identical to v2.0. All
downstream sections are outputs of the pipeline in this directory
and may be edited only to preserve logical consistency with the
main axis and the empirical results.

---

## Three-tier data principle

| Tier | Definition | Where used |
|---|---|---|
| I | Real observed data (Yahoo Finance + FRED + CBOE placebo) | §5 empirical, §S.4 robustness, §S.5 data appendix |
| II | Real-data proxy / mediator | (unused; no main-axis claim requires a proxy) |
| III | Principled theoretical simulation | §3 CLT coverage MC, §5.4 persistence-channel MC, §S.2/§S.3 |

All 40 tables and figures in v3.0 trace back to Tier I or Tier III.
No placeholders, no fabricated numbers.

---

## Directory layout

```
submission_v3_0/
├── README.md                     ← this file (v3.0 reviewer-facing guide)
├── Makefile                      ← one-shot rebuild targets
├── code/                         ← 40 Python scripts + run_all.py orchestrator
│   ├── run_all.py                ← Stage 0 → Stage 7 pipeline
│   ├── ftei_main_v1_2.py         ← FTEI-family main regression (canonical)
│   ├── compute_*.py              ← individual empirical / MC modules
│   ├── mc_*.py                   ← Monte Carlo modules
│   ├── oos_*.py                  ← Out-of-sample forecast modules
│   └── requirements.txt          ← pinned Python dependencies
├── data/
│   └── raw/                      ← 25 CSVs + 2 MANIFEST.json (frozen)
├── paper/
│   ├── 00_anchor_frozen.tex      ← FROZEN main axis (title + abstract + §1)
│   ├── ftei_econometrica.tex     ← master file (§2 … §8)
│   ├── section2_ftei_family.tex
│   ├── section3_asymptotic_theory.tex
│   ├── section5_empirical.tex
│   ├── section6_robustness.tex
│   ├── section7_oos.tex
│   ├── section8_conclusion.tex
│   ├── online_supplement.tex     ← OS (S.1 … S.6)
│   ├── cover_letter.tex
│   ├── references.tex            ← consolidated bibliography (43 entries)
│   ├── ftei_econometrica.pdf     ← MAIN PAPER (40 pp)
│   └── online_supplement.pdf     ← OS (21 pp)
├── results/                      ← 35 LaTeX tables + figures (v3-verified)
│   └── _verification/            ← v2 ↔ v3 numerical-drift comparison
└── docs/                         ← audit trails + delta logs
```

---

## Reviewer quick-start (three-command headline)

```bash
python code/run_all.py --stage 1   # regenerate Table 1 (main FTEI-family)
python code/run_all.py --stage 2   # regenerate Whittle d̂ + Qu W table
python code/run_all.py --stage 6   # regenerate OOS Table 12
```

Each stage is O(1 min) and produces the LaTeX table Alan reports in
the paper. Compare the freshly produced `results/*/tables/*.tex`
with the versions embedded in `paper/ftei_econometrica.pdf`.

---

## Full one-shot rebuild

```bash
make all         # data → empirical → MC → OOS → LaTeX
```

or, equivalently,

```bash
python code/run_all.py
```

### Piecewise rebuild

```bash
make check          # verify MANIFEST files present
make dry-run        # print pipeline plan
make data           # Stage 0 only (skip if data/raw/ already frozen)
make main           # Stage 1: main FTEI-family regression
make identification # Stage 2: Whittle d̂ + Qu + HAC-Andrews + placebos
make robustness     # Stage 3: subsample, alt proxies, Bai–Perron, intl
make persistence    # Stage 4: GARCH/EGARCH/GJR/Student-t MC
make theory         # Stage 5: three-regime CLT coverage + BC3
make oos            # Stage 6: OOS HAR-RV forecast (honest null)
make paper          # Stage 7: xelatex two-pass build (main + OS)
```

### Wall-clock estimates (Alan's laptop, 2026-07-30)

| Stage | Wall-clock | v3.0 status |
|---|---|---|
| 0 data download | ~5 min | Skipped (frozen `data/raw/`) |
| 1 main empirical | ~30 s | Re-ran; zero drift |
| 2 identification | ~1 min | Re-ran; zero drift |
| 3 robustness | ~2 min | Re-ran; zero drift |
| 4 persistence MC | ~40 min | Inherited from v2.0 (DGP-simulated) |
| 5 theory MC | ~30 min | Inherited from v2.0 (DGP-simulated) |
| 6 OOS forecast | ~1 min | Re-ran; zero drift |
| 7 LaTeX build | ~30 s | main 40 pp, OS 21 pp, 0 errors |
| **Empirical re-run total** | **≈ 5 min** | |
| **Full pipeline (with MC)** | **≈ 1 h 20 min** | (MC re-run optional) |

---

## Environment (frozen)

* Python **3.11.10** (Alan's `venv_gpt_acad`)
* numpy **1.26.4** · scipy **1.17.1** · pandas **3.0.3**
  · statsmodels **0.14.6** · matplotlib **3.11.1**
* xelatex (TeX Live 2024+ or MiKTeX equivalent)
* FRED API key exported as `FRED_API_KEY` in `code/.env` (only needed
  if regenerating raw data; a frozen copy already ships in `data/raw/`)

---

## Frozen main axis

`paper/00_anchor_frozen.tex` — title, authors, abstract, §1
Introduction. Any character-level change requires a new release
(v3.1+) and re-consent from both authors.

---

## Verified claim × evidence matrix

Full mapping in `docs/PIPELINE_MAP.md`. Summary:

| Main-axis claim | Tier | Evidence table / script |
|---|---|---|
| C1 FTEI definition (spectral entropy) | II theory | §2 (Inouye 1991, Powell–Percival 1979) |
| C2 Consistency + 3-regime CLT | III MC | §3 + `results/theory_mc/table_clt_coverage.tex` |
| C3 BC3 nominal Wald coverage | III MC | §3.4 + `results/theory_mc/` |
| C4 Invariance argument (log-vol canonical) | I real | §2.4 + `results/main/regression_family.tex` |
| C5 Robust negative β_vix | I real | §5.2 + `results/main/regression_family.tex` |
| C6a Alt RV proxies (YZ, GK) preserve sign | I real | `results/robustness/alt_proxies/table_alt_proxies.tex` |
| C6b Cross-asset placebo (OVX/GVZ/EVZ) | I real | `results/identification/tables/table_cboe_placebo.tex` |
| C6c 2019 endogenous break preserves canonical | I real | `results/robustness/subsample_endogenous/table_subsample_endog.tex` |
| C7 OOS null vs HAR-RV | I real | §7 + `results/oos/table_oos.tex` |
| C8 Diagnostic-not-forecaster positioning | interpretive | §8 conclusion, follows C5 + C7 |

---

## Contact

* **Corresponding author:** Yongjun Hua (`huayongjun@cqu.edu.cn`)
* **First author:** Hongjun Gou (`gouhongjun_bs@cq.icbc.com.cn`)

---

## Version history

* **v3.0 (2026-07-30)** — **Verified-reproducibility refresh.**
  All four empirical stages (1 / 2 / 3 / 6) re-executed on real data;
  35 / 35 LaTeX tables match v2.0 with **zero numerical drift**.
  Post-v2.0 audit fixes (P1 dead bibitems, P2 sign-preservation
  qualifier, P3 Table 5 MC-variability note) are integrated. Main
  paper 40 pp / OS 21 pp / 0 undefined references / 0 hard errors.
* **v2.0 (2026-07-28)** — Frozen main axis + full pipeline
  regeneration. Berry–Esseen empirical constant corrected to
  $\hat\rho_{\mathrm{BE}} \in [1.89, 4.02]$.
* **v1.0 (2026-07-27)** — First internal audit release with all five
  P0-补强 tasks (P0-2 / M2 / D6 / DA-6 / VRP).
