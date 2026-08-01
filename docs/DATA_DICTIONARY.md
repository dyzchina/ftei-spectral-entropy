# DATA_DICTIONARY.md — 25 datasets used in FTEI v1.0 submission

> All datasets live in `data/raw/`. Two MANIFEST files record md5 hashes.
> Every empirical claim in the manuscript is anchored to one or more entries below.

## Manifest files

| File | Coverage | Cardinality |
|------|----------|-------------|
| `data/raw/MANIFEST.json` | Yahoo Finance + FRED main series | 22 datasets |
| `data/raw/MANIFEST_placebo.json` | FRED CBOE placebo family | 3 datasets |

---

## Group 1 — US Equity Indices (3 datasets)

The core empirical universe. All results in `results/main/` and `results/identification/` derive from these three files.

| Ticker | File | Source | First obs | Last obs | Columns | Anchor claim |
|--------|------|--------|-----------|----------|---------|--------------|
| ^GSPC | `GSPC.csv` | Yahoo | 2000-01-03 | 2024-12-30 | OHLC + Adj Close + Volume | E1, E2, E3, E4, E5, P1 |
| ^IXIC | `IXIC.csv` | Yahoo | 2000-01-03 | 2024-12-30 | OHLC + Adj Close + Volume | E1, E2, E3, E4, E5, P1 |
| ^DJI  | `DJI.csv`  | Yahoo | 2000-01-03 | 2024-12-30 | OHLC + Adj Close + Volume | E1, E2, E3, E4, E5, P1 |

**Note on OHLC columns**: the High/Low columns of these three files serve dual duty. The `Adj Close` column produces log-returns used for FTEI-M/R1/R2. The OHLC quartet feeds the Yang-Zhang and Garman-Klass estimators (L2 proxies for 5-min RV) in §6.2 (E2). No new file is required for the proxy analysis.

---

## Group 2 — International Equity Indices (6 datasets)

Used in `results/robustness/international/` for the cross-country robustness table (§S.4). Extend the E1 pattern to non-US markets.

| Ticker | File | Country | Source |
|--------|------|---------|--------|
| ^GDAXI | `GDAXI.csv` | Germany | Yahoo |
| ^FTSE | `FTSE.csv` | UK | Yahoo |
| ^FCHI | `FCHI.csv` | France | Yahoo |
| ^N225 | `N225.csv` | Japan | Yahoo |
| ^HSI | `HSI.csv` | Hong Kong | Yahoo |
| 000001.SS | `000001_SS.csv` | China (mainland) | Yahoo |

---

## Group 3 — Cross-Asset Instruments (4 datasets)

Control variables and cross-asset placebo denominators.

| Ticker | File | Asset class | Source |
|--------|------|-------------|--------|
| GC=F | `GC_F.csv` | Gold futures | Yahoo |
| CL=F | `CL_F.csv` | WTI crude oil futures | Yahoo |
| DX-Y.NYB | `DX-Y_NYB.csv` | US Dollar Index | Yahoo |
| TLT | `TLT.csv` | 20+Y Treasury ETF | Yahoo |

---

## Group 4 — CBOE Placebo Family (3 datasets, NEW 2026-07-27)

The empirical backbone of the identification argument in §5.3 (Module C). Persisted to disk on 2026-07-27 by `download_placebo_data.py`, replacing the in-memory pipeline used before.

| Series ID | File | Description | First obs | Last obs | Rows | Anchor claim |
|-----------|------|-------------|-----------|----------|------|--------------|
| OVXCLS | `OVXCLS.csv` | CBOE Crude Oil ETF Volatility Index | 2007-05-10 | 2024-12-31 | 4444 | **E3, P1** |
| GVZCLS | `GVZCLS.csv` | CBOE Gold ETF Volatility Index | 2008-06-03 | 2024-12-31 | 4176 | **E3, P1** |
| EVZCLS | `EVZCLS.csv` | CBOE EuroCurrency ETF Volatility Index | 2007-11-01 | 2024-12-31 | 4314 | **E3, P1** |

**Historical note on VSTOXX**: the original design used Yahoo ticker `^V2TX` (Euro Stoxx 50 volatility index). Yahoo delisted this ticker in 2024, and the alternative source stooq now serves JS-obfuscated pages that block automated scraping. The paper's cross-asset placebo argument was therefore re-implemented on the CBOE OVX/GVZ/EVZ triple, all served by FRED under a stable public API. See `docs/CLAIM_MAP.md` E3 for the resulting empirical anchor.

---

## Group 5 — FRED Macro, Rates, and Sentiment (9 datasets)

Standard control variables used throughout the joint and identification regressions.

| Series ID | File | Description | Sub-group |
|-----------|------|-------------|-----------|
| VIXCLS | `VIXCLS.csv` | CBOE VIX (daily close) | sentiment |
| DGS10 | `DGS10.csv` | 10Y Treasury constant maturity | rates |
| DGS2 | `DGS2.csv` | 2Y Treasury constant maturity | rates |
| T10Y2Y | `T10Y2Y.csv` | Term spread (10Y - 2Y) | rates |
| BAA | `BAA.csv` | Moody's Baa corporate bond yield | credit |
| AAA | `AAA.csv` | Moody's Aaa corporate bond yield | credit |
| DFF | `DFF.csv` | Federal Funds Effective Rate (daily) | policy |
| CPIAUCSL | `CPIAUCSL.csv` | CPI-U All Items SA | macro |
| UNRATE | `UNRATE.csv` | Unemployment rate | macro |

The VIX (VIXCLS) is the singular headline covariate throughout the paper (anchor claims E1, E3, E4, P1).

---

## Grand total

| Group | Datasets |
|-------|----------|
| 1. US Equity | 3 |
| 2. International | 6 |
| 3. Cross-Asset | 4 |
| 4. CBOE Placebo | 3 |
| 5. FRED Macro/Rates | 9 |
| **Total** | **25** |

---

## Reproducibility notes

* Every file is downloaded fresh by `code/download_data.py` (Groups 1-3, 5) or `code/download_placebo_data.py` (Group 4).
* Two MANIFEST files record md5 hashes for every file. A referee can verify data integrity by running `md5sum data/raw/*.csv` after `make data` and comparing with the MANIFEST entries.
* All files use ISO date format `YYYY-MM-DD` on the Date column.
* FRED files carry a single value column named after the series ID.
* Yahoo files carry the standard `Open / High / Low / Close / Adj Close / Volume` quintet.
* Missing observations (weekends, holidays) are handled with forward-fill up to 1 business day inside `ftei_main.py`; longer gaps are dropped from the analysis window.
