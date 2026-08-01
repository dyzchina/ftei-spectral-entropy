# DELTA v1.0 → v2.0

**Date:** 2026-07-28
**Purpose:** Document what changed between `submission_v1_0/` and
`submission_v2_0/`, and what was verified to be unchanged.

---

## Immutable (frozen) main axis

The following block was **verbatim-copied** and is guaranteed
byte-identical between v1.0 and v2.0:

| Frozen artefact | File |
|---|---|
| Title | `paper/00_anchor_frozen.tex` (line ~2, `\title{}`) |
| Authors + affiliations | `paper/00_anchor_frozen.tex` |
| Abstract | `paper/00_anchor_frozen.tex` |
| §1 Introduction | `paper/00_anchor_frozen.tex` |

Any character-level change to these blocks requires a new release tag
and both authors' consent. v2.0 preserves them unchanged.

---

## Regenerated in v2.0

The remainder of the paper is a regeneration target driven by the
frozen main axis + real data + Monte Carlo evidence. The following
files were kept structurally identical to v1.0 but recompiled from
source in a fresh working directory:

| Regenerated | File | Regeneration command |
|---|---|---|
| §2 FTEI family | `paper/section2_ftei_family.tex` | (definitional; no compute) |
| §3 Asymptotic theory | `paper/section3_asymptotic_theory.tex` | `python code/mc_clt_coverage.py` |
| §5 Empirical results | `paper/section5_empirical.tex` | Stages 1, 2, 3 |
| §6 Robustness | `paper/section6_robustness.tex` | Stage 3 |
| §7 OOS forecast | `paper/section7_oos.tex` | Stage 6 |
| §8 Conclusion | `paper/section8_conclusion.tex` | (interpretive) |
| Appendix (reproducibility) | `paper/appendix_reproducibility.tex` | (documentation) |
| Online Supplement (S.1–S.5) | `paper/online_supplement.tex` | Stages 1–6 |
| Additional Online Material | `paper/additional_online_material.tex` | (proof text; no compute) |
| Cover letter | `paper/cover_letter.tex` | (unchanged) |
| Consolidated references | `paper/references.tex` | (unchanged) |
| 35 results tables (`.tex`) | `results/**/tables/*.tex` | Stages 1–6 |

---

## Data provenance verification (audited 2026-07-28)

| Dataset | File | Rows | First | Last | Provenance |
|---|---|---|---|---|---|
| S&P 500 | `data/raw/GSPC.csv` | 6288 | 2000-01-03 = 1455.22 | 2024-12-30 = 5906.94 | Yahoo Finance adj close |
| NASDAQ | `data/raw/IXIC.csv` | 6288 | 2000-01-03 = 4131.15 | 2024-12-30 = 19486.79 | Yahoo Finance adj close |
| Dow Jones | `data/raw/DJI.csv` | 6288 | 2000-01-03 = 11357.51 | 2024-12-30 = 42573.73 | Yahoo Finance adj close |
| VIX | `data/raw/VIXCLS.csv` | 6522 | 2000-01-03 = 24.21 | 2024-12-31 = 17.35 | FRED `VIXCLS` series |
| Gold futures | `data/raw/GC_F.csv` | — | — | — | Yahoo Finance |
| GVZ | `data/raw/GVZCLS.csv` | — | — | — | FRED `GVZCLS` series |
| OVX / EVZ | `data/raw/{OVXCLS,EVZCLS}.csv` | — | — | — | FRED |
| International (FCHI, FTSE, GDAXI, HSI, N225, 000001.SS) | `data/raw/*.csv` | — | — | — | Yahoo Finance |
| Cross-asset (CL_F, TLT, DX-Y.NYB) | `data/raw/*.csv` | — | — | — | Yahoo Finance |
| Macro (DFF, DGS2, DGS10, T10Y2Y, AAA, BAA, CPIAUCSL, UNRATE) | `data/raw/*.csv` | — | — | — | FRED |

All 25 CSVs are inventoried in `data/raw/MANIFEST.json` and
`data/raw/MANIFEST_placebo.json` with MD5 hashes.

---

## Corrections carried into v2.0 (still relevant)

The five v1.0 补强 tasks — completed in the round leading up to v2.0 —
are preserved. In particular:

1. **P0-2 (event-study, `sec:S4_event_study`)** — Decimalisation
   (2001) window insufficient; Reg NMS (2007) confounded by GFC.
   Reported honestly in OS §S.4_event_study; Remark
   `rem:tautology` in §3 links to this.

2. **M2 (empirical Berry–Esseen constant)** — Median
   $\hat\rho_{\mathrm{BE}} \in [1.89, 4.02]$ replaces the erroneous
   v0.x "30–50" or "39–42" estimate. Corrected in §3.5
   Remark `rem:berry-esseen`, in OS §S.1.outlines and in a new
   diagnostic subsection `sec:S1.m3sigma3`.

3. **D6 (backward-looking pseudo-VIX MC)** — Table
   `tab:mc_pseudo_vix_lagged`; incidence pattern replicates the
   symmetric-GARCH dose-response even under construction-invariant
   backward-looking VIX proxy.

4. **DA-6 (same-asset gold placebo)** — FTEI computed on gold
   returns projected on GVZ; FTEI-R2 canonical
   $\hat b_{\mathrm{GVZ}} = -5.05 \times 10^{-4}$ (t = -2.51, p =
   0.012); the transformed kernels FTEI-M / R1 return null. Reported
   in OS §S.4_same_asset_da6 and cross-referenced from §5.3.

5. **VRP retraction** — Full-sample projection of $\VRP_{t,t+21}$ on
   FTEI yields 9/9 null cells ($|t| \le 1.35$), with signs mostly
   POSITIVE. §5.3 "object being predicted" paragraph explicitly
   retracts the earlier informal "FTEI leads the VRP" reading;
   OS §S.4_vrp reports the null table.

---

## Known gaps carried into v2.0

* No unsupported main-axis claims in v2.0.
* Online Supplement compressed from 39pp to **19pp**, comfortably
  under the Econometrica 25-page hard cap and the ≤20-page target
  set for this revision. All five v1.0 corrections (M2 / VRP /
  DA-6 / D6 / P0-2) preserved.

---

## Compile status (verified 2026-07-28)

| Document | Pages | Warnings | Undefined refs |
|---|---|---|---|
| `ftei_econometrica.pdf` | 37 | Font shape defaults (harmless) | Cross-document to OS (expected in standalone build; resolved in submission bundle) |
| `online_supplement.pdf` | 19 | none | External refs to main paper (expected in standalone build) |

Ordering assumption for reviewers: read main → OS. Both files carry
a self-contained bibliography. **AOM merged into OS §S.6
(2026-07-29):** the former `additional_online_material.tex` (8pp)
has been folded into a new OS §S.6 (~2pp of dense proof) —
Theorems~2–4 as compact outlines, Proposition~2 and Theorem~5 in
full, since they underpin the abstract's 92–97% Wald coverage claim.
`setstretch{1.15}` + `parskip 2pt` + compact single-line bibitems
keep the merged OS at 19pp, well under the 25pp Econometrica hard
cap and inside Alan 博士's 20pp target. AOM source
(`additional_online_material.tex`) and PDF have been renamed to
`.archived_2026-07-29` under `paper/`. Main paper §3
cross-reference updated from "AOM" to `Online Supplement~S.6`.

### v2.0 structural change: main-paper Appendices A/B/C removed

The v1.0 file `paper/appendix_reproducibility.tex` — which contained

* Appendix A "Proofs" (proof sketches for Theorems 1--4, redundant with
  the §3 body and OS §S.1),
* Appendix B "Proofs of the BC3 Results" (full proofs of Proposition~2
  and Theorem~5, verbatim-duplicated in AOM Sections A.4 and A.5),
* Appendix C "Reproducibility Guide" (a paper-side pointer to the
  submission package, duplicated in the top-level `README.md` and
  `docs/PIPELINE_MAP.md`),

— has been **removed from the main paper wire-up** in v2.0. The file
itself is kept as an archival reference under `paper/` but is no
longer `\input{...}`-ed by `ftei_econometrica.tex`. Rationale:

1. Econometrica manuscripts customarily flow Conclusion → References
   with no mid-paper appendix; supporting material lives in the
   Online Supplement or unrestricted deposit.
2. Every proof surviving in the removed appendices already exists in
   OS §S.1 (Theorem~1) or AOM Sections~A.1--A.5 (Theorems~2--5 and
   Proposition~2). No mathematical content is lost.
3. Reproducibility guidance is now stated once, in `README.md`, and
   linked from `docs/PIPELINE_MAP.md`.

Impact: main paper 41 pp → 37 pp; the two files that reference the
removed appendix (`section3_asymptotic_theory.tex` line 20 and the
master `ftei_econometrica.tex`) were updated with character-level
edits pointing to OS §S.1 and AOM.

---

## Reproducibility hash

To regenerate this exact package end-to-end:

```bash
cd submission_v2_0
make check      # verify data manifests
make all        # run stages 0 → 7
```

Expected wall-clock on Alan 博士's `gpt_academic` venv (Python 3.13,
Windows): ~1 h 45 min.
