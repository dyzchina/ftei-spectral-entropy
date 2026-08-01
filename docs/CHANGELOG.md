# CHANGELOG — submission_v1_0 vs. submission (legacy)

> This file records the delta between the previous `submission/` directory
> (v3.0-γ manuscript as of 2026-07-27 pre-morning) and the fresh
> `submission_v1_0/` reproducibility package.

## Design principle (Alan 博士 signoff 2026-07-27)

The v1.0 package is regenerated from a **frozen main-axis** (Title + Abstract + §1 Introduction) combined with the **three-tier data principle**:

1. **L1 real data** → direct empirical estimation
2. **L2 real proxy** → intermediate empirical (with explicit disclosure)
3. **L3 evidence-based simulation** → Monte Carlo grounded in a canonical DGP

All other manuscript content (§2 onwards, appendices, Online Supplement, AOM) is regenerated to be logically consistent with the anchor + the three-tier assets. The legacy `submission/` directory is preserved as reference only.

---

## Directory-level changes

| Concept | Legacy `submission/` | v1.0 `submission_v1_0/` |
|---------|---------------------|-------------------------|
| Empirical outputs root | `results_v2/` (23 flat subdirs) | `results/` reorganised into 6 semantic groups: main / identification / persistence / robustness / theory_mc / oos |
| Scripts root | `scripts/` (mixed download + analysis) | `code/` (same contents + `run_all.py` orchestrator) |
| Reproducibility entry point | `Makefile` (partial) + `README.replication.md` (partial) | `code/run_all.py` + upgraded `Makefile` + full `docs/README.replication.md` |
| Main-axis freeze | none (all sections editable) | `paper/00_anchor_frozen.tex` + `docs/CLAIM_MAP.md` |
| CBOE placebo provenance | in-memory in `compute_referee_response.py` only | persisted CSV + separate `MANIFEST_placebo.json` |

---

## File-level changes

### New files (created for v1.0)

| Path | Purpose |
|------|---------|
| `paper/00_anchor_frozen.tex` | Frozen Title + Abstract + §1 Introduction (extracted from v3.0-γ) |
| `code/run_all.py` | Eight-stage orchestrator with dry-run, skip, and per-stage entrypoints |
| `Makefile` | High-level wrappers for `run_all.py` |
| `docs/README.replication.md` | Complete reproducibility guide |
| `docs/CLAIM_MAP.md` | Anchor claim → data → table traceability audit |
| `docs/DATA_DICTIONARY.md` | Full 25-dataset dictionary with md5 references |
| `docs/CHANGELOG.md` | This file |

### Copied (unchanged) from legacy

| Path | Origin |
|------|--------|
| `data/raw/*.csv` + MANIFESTs (27 files) | `submission/data/raw/` |
| `code/*.py` (34 scripts) | `submission/scripts/` |
| `results/main/` | `submission/results_v2/main/` |
| `results/identification/` | `submission/results_v2/robustness_ecametric/` |
| `results/persistence/{symmetric,asymmetric,studentt}/` | `submission/results_v2/simulation{,_asym,_studentt}/` |
| `results/robustness/{subsample_endogenous,subsample_gfc,alt_proxies,...}/` | `submission/results_v2/{subsample_endogenous,subsample,alt_proxies,...}/` |
| `results/theory_mc/` | `submission/results_v2/mc_clt/` |
| `results/oos/` | `submission/results_v2/oos/` |

### To be regenerated (R2 – R5)

| Path | Regeneration round |
|------|-------------------|
| `paper/ftei_econometrica.tex` (§2 – §8, everything after §1) | R2 (§2 + §3) + R3 (§5) + R4 (§6, §7, §8) |
| `paper/section3_asymptotic_theory.tex` | R2 (mainly copied, character-level micro-edits for numbering) |
| `paper/online_supplement.tex` | R5 |
| `paper/additional_online_material.tex` | R5 (mainly copied) |
| `paper/references.bib` | R5 (consolidated from existing sources) |

---

## Key policy decisions (locked)

1. **Canonical FTEI spec** = FTEI-M (log|r_t|). The main-axis §1 already commits to `\log|r_t|` as canonical on a priori grounds (Nelson 1991 + Corsi 2009 + ABD 2007). FTEI-R2 becomes robustness-only.
2. **International markets** stay in Online Supplement §S.4; the main paper §5.1 explicitly declares a US-only baseline.
3. **5-min RV proxy fallback**: since TAQ tick data is not acquired, §6.2 uses Yang-Zhang and Garman-Klass OHLC estimators as L2 proxies with explicit disclosure. The absent 5-min RV is flagged as a future-revision item.
4. **Berry-Esseen numerical calibration** stays in Remark 1 with GARCH(1,1) constants m₃/σ³ ∈ {39, 40, 42}; no new MC is required.

---

## Verification bar for R5

Before v1.0 can be tagged for submission, the following must pass:

- [ ] `make check` succeeds (both MANIFESTs present)
- [ ] `make dry-run` prints a plan with 8 stages, no missing scripts
- [ ] `make all` completes with `_pipeline_status.json` showing 8 × `"status": "ok"`
- [ ] Compiled `ftei_econometrica.pdf` ≤ 45 pages, 0 undefined refs, 0 undefined citations
- [ ] Compiled `online_supplement.pdf` ≤ 25 pages
- [ ] Compiled `additional_online_material.pdf` ~ 8 pages
- [ ] Every claim in `CLAIM_MAP.md` traces to a non-empty table or figure in `results/`
- [ ] `docs/CLAIM_MAP.md` and `docs/DATA_DICTIONARY.md` are in sync with `results/` file names
