# FTEI x Econometrica -- v1.0 Reproducibility Package

**Paper:** *A Spectral-Entropy Diagnostic of Volatility in the Frequency Domain: Asymptotic Theory and Evidence from Equity Markets*

**Authors:** Hongjun Gou (ICBC, Beijing) + Yongjun Hua (Chongqing University, corresponding)

**Target journal:** Econometrica

---

## Directory layout

```
submission_v1_0/
├── paper/                      # LaTeX sources + compiled PDFs
│   ├── 00_anchor_frozen.tex    # Frozen main-axis (Title + Abstract + §1)
│   ├── ftei_econometrica.tex   # Main paper (regenerated from anchor)
│   ├── section3_asymptotic_theory.tex
│   ├── online_supplement.tex   # Online Supplement (proofs, extended MC)
│   ├── additional_online_material.tex   # Long proofs (Thm 2/3/4, Prop 2, Thm 5)
│   └── references.bib
├── code/                       # All Python source (34 scripts)
│   ├── run_all.py              # ★ One-shot orchestrator
│   ├── download_data.py        # Yahoo + FRED downloader
│   ├── download_placebo_data.py# CBOE placebo (OVX/GVZ/EVZ)
│   ├── ftei_main.py            # Core FTEI estimator
│   └── ...                     # 30+ analysis scripts
├── data/raw/                   # 25 CSVs + 2 MANIFESTs (md5-fingerprinted)
├── results/                    # All tables, figures, JSON outputs
│   ├── main/
│   ├── identification/
│   ├── persistence/
│   ├── robustness/
│   ├── theory_mc/
│   └── oos/
├── docs/                       # Documentation
│   ├── README.replication.md   # This file
│   ├── CLAIM_MAP.md            # Anchor claim -> data -> table trace
│   ├── DATA_DICTIONARY.md      # Full data-source dictionary
│   └── CHANGELOG.md            # v1.0 delta vs. old submission/
├── Makefile                    # Wrappers for run_all.py
└── requirements.txt            # Pinned Python dependencies
```

---

## Quick start (three commands)

```bash
# 1. Install Python dependencies
pip install -r code/requirements.txt

# 2. Place FRED_API_KEY in code/.env
echo 'FRED_API_KEY=<your-key-here>' > code/.env

# 3. Run the entire pipeline
make all
```

This produces:

* All 25 raw CSVs in `data/raw/`
* All regression tables and figures in `results/**/`
* Three compiled PDFs in `paper/`:
  * `ftei_econometrica.pdf` (main paper, ~45 pp)
  * `online_supplement.pdf` (~24 pp)
  * `additional_online_material.pdf` (~8 pp)

Total wall-clock time: 60-120 minutes on a modern laptop (dominated by Monte Carlo in Stages 4 and 5).

---

## Selective reproduction (individual stages)

Any single stage can be run in isolation:

```bash
make data           # Stage 0: download raw data (~5 min)
make main           # Stage 1: main FTEI regressions (~2 min)
make identification # Stage 2: identification analysis (~3 min)
make robustness     # Stage 3: full robustness suite (~10 min)
make persistence    # Stage 4: persistence-channel MC (~30 min)
make theory         # Stage 5: three-regime CLT coverage MC (~40 min)
make oos            # Stage 6: OOS HAR-RV comparison (~3 min)
make paper          # Stage 7: LaTeX build (~1 min)
```

Alternatively, use `run_all.py` directly:

```bash
python code/run_all.py --stage 2        # only Stage 2
python code/run_all.py --skip 4,5       # skip both Monte Carlo stages
python code/run_all.py --dry-run        # print plan without executing
```

---

## Data provenance

All raw data is downloaded from public sources:

* **Yahoo Finance** (16 tickers) via `yfinance` library
* **FRED** (9 series) via `fredapi` library, requires personal API key
* **FRED CBOE placebo** (3 series: OVX/GVZ/EVZ) via `fredapi`, uses same key

Two independent MANIFEST files record md5 hashes, row counts, and date ranges:

* `data/raw/MANIFEST.json` -- 22 main-paper datasets
* `data/raw/MANIFEST_placebo.json` -- 3 CBOE placebo datasets

The 25th "dataset" is not a separate file: the Yang-Zhang and Garman-Klass proxies (used in §6.2) are computed directly from the OHLC columns of GSPC/IXIC/DJI, which are already stored in Yahoo files.

---

## Claim-to-data traceability

Every claim in the abstract and Introduction is traced to a specific table/figure in `docs/CLAIM_MAP.md`. The three-tier data principle governs which claims may appear:

| Tier | Meaning | Example |
|------|---------|---------|
| **L1** | Real data -> direct empirical estimation | US equity FTEI-VIX regression |
| **L2** | Real proxy -> intermediate empirical (with disclosure) | Yang-Zhang OHLC as 5-min-RV substitute |
| **L3** | Evidence-based Monte Carlo simulation with cited DGP | Three-regime CLT coverage MC |

No claim may appear in any regenerated section unless it is listed in `CLAIM_MAP.md`.

---

## Verifying reproducibility

After a full pipeline run:

```bash
make check          # verify both MANIFEST files exist
cat results/_pipeline_status.json    # inspect stage-by-stage status
```

Referees who wish to verify md5 fingerprints against the manuscript should compare `MANIFEST.json` / `MANIFEST_placebo.json` with the file paths cited in `docs/DATA_DICTIONARY.md`.

---

## System requirements

* Python >= 3.10 (tested on 3.13)
* xelatex (TeX Live 2023 or later)
* ~2 GB free disk space
* Internet connection for Stage 0 (data download)
* FRED API key (free registration at https://fred.stlouisfed.org/docs/api/api_key.html)

Recommended: use the venv shipped with gpt_academic at
`C:/Users/dyzchina/.openclaw/workspace/gpt_academic/venv_gpt_acad/`
which already has all pinned dependencies.

---

## License

Data downloads are performed under the terms of Yahoo Finance and FRED's respective public-data licenses. All Python code is released for academic non-commercial reproduction under the same terms as the manuscript.

---

## Contact

Corresponding author: Yongjun Hua (huayongjun@cqu.edu.cn)
First author: Hongjun Gou (gouhongjun_bs@cq.icbc.com.cn)
