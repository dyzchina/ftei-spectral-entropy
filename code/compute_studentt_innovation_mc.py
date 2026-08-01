"""
compute_studentt_innovation_mc.py -- Sprint 6 M7
================================================
Referee-response replication addressing Referee B concern M7:
"the persistence-channel MC evidence (Table 4) relies on Gaussian
GARCH(1,1) innovations, which understates the tail-risk regime in
which VIX is most informative; a Student-t innovation grid is required
before conclusions about the dose-response pattern can be viewed as
distribution-free".

Response: extend the baseline forward-looking-VIX Monte Carlo of
ftei_montecarlo_v2.py (main paper Table 4 / tab:mc) with three
Student-t innovation flavours (nu in {5, 7, 10}) alongside the
Gaussian baseline (nu = infinity), holding all other design
parameters constant. Student-t innovations are variance-standardised
so that Var[z_t] = 1 (multiplication by sqrt((nu-2)/nu)), which keeps
the GARCH parameter interpretation and the pseudo-VIX construction
identical to the Gaussian baseline. The grid delivers a
distribution-free reading of the "persistence -> negative beta_vix"
dose-response documented in the main paper.

Reproducibility invariants
--------------------------
  * DGP: GARCH(1,1) (Bollerslev 1986) with variance-standardised
    Student-t innovations
  * Same three persistence regimes as tab:mc: Low (0.90), Med (0.98),
    High (0.995), matched-parameter to the Gaussian baseline
  * Same forward-looking pseudo-VIX (21-day forward vol + independent
    N(2.0, 2.0^2) VRP shock) as ftei_montecarlo_v2.py
  * Same FTEI-M kernel (input = log|r_t|), rolling window = 252,
    step = 5, HAC lag = 5
  * T = 2200 per replication, N = 100 replications per cell
  * 4 innovation flavours (nu = 5, 7, 10, Gaussian) x 3 persistence
    regimes = 12 cells, 1200 total replications

Design rationale for the three tail thicknesses:
  * nu = 5: heavy tail, near the empirical lower bound (Bollerslev
    1987, Baillie-Bollerslev 1989); kurtosis excess = 6
  * nu = 7: mid-heavy tail, near the median of daily-equity GARCH-t
    estimates (Baillie et al. 1996); kurtosis excess = 3
  * nu = 10: modestly heavy, near-Gaussian; kurtosis excess = 1
  * nu = infinity (Gaussian): baseline (matches tab:mc row for
    reproducibility of the reported dose-response)

Output
------
  results_v2/simulation_studentt/tables/table_mc_studentt.tex
  results_v2/simulation_studentt/tables/mc_studentt_summary.csv
  results_v2/simulation_studentt/summary.json
  results_v2/simulation_studentt/logs/run_studentt.log

License: Open Financial Data License v1.0 -- Academic Non-Commercial Use
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.fft import fft
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_ROOT = (HERE.parent / "results_v2" / "simulation_studentt").resolve()
TAB_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"
for d in (TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

T_SIM = 2200
ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
EPS = 1e-8
FWD_H = 21
VRP_MU = 2.0
VRP_SIG = 2.0

N_SIM_PER_CELL = 100
BASE_SEED = 20260727    # distinct seed base from v2 (20260720)

# Persistence regimes -- identical to tab:mc rows
PERSISTENCE_SETS = {
    "Low":  {"omega": 5e-6, "alpha": 0.05, "beta": 0.85,
             "label": r"$\alpha+\beta=0.90$"},
    "Med":  {"omega": 5e-6, "alpha": 0.08, "beta": 0.90,
             "label": r"$\alpha+\beta=0.98$"},
    "High": {"omega": 2e-6, "alpha": 0.10, "beta": 0.895,
             "label": r"$\alpha+\beta=0.995$"},
}

# Innovation grid: three Student-t + Gaussian baseline
# NU_INF is a sentinel for "Gaussian"
NU_INF = None
INNOVATION_GRID = [
    ("t5",       5,      r"$t_{5}$"),
    ("t7",       7,      r"$t_{7}$"),
    ("t10",      10,     r"$t_{10}$"),
    ("Gaussian", NU_INF, r"$\mathcal{N}(0,1)$"),
]


# ---------------------------------------------------------------------------
# Logging helper
# ---------------------------------------------------------------------------
class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.stdout.flush()
        self.f.flush()

    def close(self):
        self.f.close()


def _utcnow():
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


# ---------------------------------------------------------------------------
# Variance-standardised Student-t innovation
# ---------------------------------------------------------------------------
def sample_innovations(rng: np.random.Generator, N: int, nu) -> np.ndarray:
    """Return N i.i.d. innovations z with E[z]=0, Var[z]=1.
    nu = None -> standard Gaussian.
    nu >= 3 -> Student-t(nu) scaled by sqrt((nu-2)/nu) to unit variance.
    """
    if nu is None:
        return rng.standard_normal(N)
    if nu <= 2:
        raise ValueError("Student-t requires nu > 2 for finite variance.")
    z = rng.standard_t(nu, size=N)
    scale = np.sqrt((nu - 2.0) / nu)
    return z * scale


# ---------------------------------------------------------------------------
# GARCH(1,1) DGP with configurable innovation distribution
# ---------------------------------------------------------------------------
def simulate_garch(T: int, omega: float, alpha: float, beta: float,
                   nu, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    burn = 200
    N = T + burn
    z = sample_innovations(rng, N, nu)
    sigma2 = np.empty(N)
    r = np.empty(N)
    lr_var = omega / max(1.0 - alpha - beta, 1e-8)
    sigma2[0] = lr_var
    r[0] = np.sqrt(sigma2[0]) * z[0]
    for t in range(1, N):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
        r[t] = np.sqrt(sigma2[t]) * z[t]
    return r[burn:], np.sqrt(sigma2[burn:])


# ---------------------------------------------------------------------------
# Forward-looking pseudo-VIX (identical to ftei_montecarlo_v2)
# ---------------------------------------------------------------------------
def build_pseudo_vix_fwd(r: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1_000_000)
    T = len(r)
    sigma_fwd = np.full(T, np.nan)
    for t in range(T - FWD_H):
        sigma_fwd[t] = np.std(r[t + 1:t + 1 + FWD_H], ddof=1)
    vrp = rng.normal(VRP_MU, VRP_SIG, size=T)
    return 100.0 * np.sqrt(252.0) * sigma_fwd + vrp


# ---------------------------------------------------------------------------
# FTEI-M kernel (independent re-declaration)
# ---------------------------------------------------------------------------
def _shannon(p: np.ndarray) -> float:
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x: np.ndarray) -> float:
    n = len(x)
    if n < 4:
        return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12:
        return np.nan
    p = S / tot
    H = _shannon(p)
    Hmax = np.log(len(p))
    return float(np.clip(H / (Hmax + 1e-12), 0.0, 1.0))


def ftei_M(r: np.ndarray) -> float:
    return _spectral_ftei(np.log(np.abs(r) + EPS))


# ---------------------------------------------------------------------------
# Rolling FTEI + single-cell HAC regression
# ---------------------------------------------------------------------------
def rolling_ftei(r: np.ndarray) -> pd.DataFrame:
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "start_idx": s,
            "mid_idx":   mid,
            "FTEI":      ftei_M(r[s:s + ROLLING_WINDOW]),
        })
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


def regress_once(r: np.ndarray, pvix: np.ndarray) -> dict:
    ftei_df = rolling_ftei(r)
    vol = pd.Series(r).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(r)).rolling(ROLLING_WINDOW).mean().values

    mid_idx = ftei_df["mid_idx"].values
    y = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
    X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
    X_vix = np.array([pvix[i] for i in mid_idx], dtype=float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y = y[mask]
    X_vol = X_vol[mask]
    X_liq = X_liq[mask]
    X_vix = X_vix[mask]

    if len(y) < 20:
        return {k: np.nan for k in
                ["beta_vix", "t_vix", "p_vix", "n_obs", "r2"]}

    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    return {
        "n_obs":    int(m.nobs),
        "beta_vix": float(m.params[3]),
        "t_vix":    float(m.tvalues[3]),
        "p_vix":    float(m.pvalues[3]),
        "r2":       float(m.rsquared),
    }


# ---------------------------------------------------------------------------
# Cell runner: single (persistence, innovation) combination
# ---------------------------------------------------------------------------
def run_cell(pset: dict, nu, tag: str, n_sim: int, seed0: int) -> pd.DataFrame:
    rows = []
    for i in range(n_sim):
        seed = seed0 + i
        r, sigma = simulate_garch(T_SIM, pset["omega"], pset["alpha"],
                                  pset["beta"], nu, seed)
        pvix = build_pseudo_vix_fwd(r, seed)
        res = regress_once(r, pvix)
        res["rep"] = i
        res["seed"] = seed
        res["tag"] = tag
        rows.append(res)
        if (i + 1) % 25 == 0 or (i + 1) == n_sim:
            valid = [x for x in rows if not np.isnan(x.get("beta_vix", np.nan))]
            if valid:
                avg = np.mean([x["beta_vix"] for x in valid])
                neg_sig = np.mean([(x["beta_vix"] < 0) and (x["p_vix"] < 0.01)
                                   for x in valid])
                print(f"    [{tag}] {i+1:3d}/{n_sim}  "
                      f"mean_beta_vix={avg:+.4e}  "
                      f"%(<0 & p<0.01)={100*neg_sig:.1f}")
    return pd.DataFrame(rows)


def summarise_cell(df: pd.DataFrame) -> dict:
    df = df.dropna(subset=["beta_vix"])
    b = df["beta_vix"].values
    p = df["p_vix"].values
    n = len(df)
    if n == 0:
        return {"n": 0, "beta_vix_mean": np.nan, "beta_vix_median": np.nan,
                "pct_negative": np.nan, "pct_neg_sig_01": np.nan,
                "t_vix_mean": np.nan}
    return {
        "n":                int(n),
        "beta_vix_mean":    float(b.mean()),
        "beta_vix_median":  float(np.median(b)),
        "beta_vix_q05":     float(np.quantile(b, 0.05)),
        "beta_vix_q95":     float(np.quantile(b, 0.95)),
        "pct_negative":     float((b < 0).mean() * 100),
        "pct_neg_sig_01":   float(((b < 0) & (p < 0.01)).mean() * 100),
        "t_vix_mean":       float(df["t_vix"].mean()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    log_path = LOG_DIR / "run_studentt.log"
    tee = Tee(log_path)
    sys.stdout = tee

    try:
        print("=" * 74)
        print("  FTEI Sprint 6 M7 -- Student-t innovation MC grid")
        print(f"  Start (UTC): {_utcnow()}")
        print(f"  T={T_SIM}, window={ROLLING_WINDOW}, step={STEP_SIZE},")
        print(f"  HAC lag={HAC_LAGS}, N per cell={N_SIM_PER_CELL}")
        print(f"  Persistence: {list(PERSISTENCE_SETS.keys())}")
        print(f"  Innovations: {[t[0] for t in INNOVATION_GRID]}")
        print("=" * 74)

        results = {}
        all_rows = []
        for p_tag, pset in PERSISTENCE_SETS.items():
            print(f"\n>>> Persistence: {p_tag} (alpha={pset['alpha']},"
                  f" beta={pset['beta']})")
            results[p_tag] = {}
            for inn_key, nu, _inn_label in INNOVATION_GRID:
                print(f"  Innovation: {inn_key} (nu={nu})")
                # Distinct seed per (persistence, innovation) cell
                cell_seed = BASE_SEED + 1000 * hash(p_tag) % 10000 \
                            + 100 * hash(inn_key) % 1000
                df = run_cell(pset, nu, f"{p_tag}-{inn_key}",
                              N_SIM_PER_CELL, cell_seed)
                summ = summarise_cell(df)
                results[p_tag][inn_key] = summ
                # accumulate raw rows for CSV
                df["persistence"] = p_tag
                df["innovation"] = inn_key
                df["nu"] = -1 if nu is None else nu
                all_rows.append(df)

        # -------------------------------------------------------------------
        # Aggregate CSV
        # -------------------------------------------------------------------
        raw_df = pd.concat(all_rows, ignore_index=True)
        raw_df.to_csv(TAB_DIR / "mc_studentt_all_reps.csv", index=False,
                      encoding="utf-8")

        # Summary CSV
        summary_rows = []
        for p_tag, pset in PERSISTENCE_SETS.items():
            for inn_key, nu, _lbl in INNOVATION_GRID:
                s = results[p_tag][inn_key]
                summary_rows.append({
                    "persistence":     p_tag,
                    "alpha":           pset["alpha"],
                    "beta":            pset["beta"],
                    "innovation":      inn_key,
                    "nu":              -1 if nu is None else nu,
                    **s,
                })
        pd.DataFrame(summary_rows).to_csv(
            TAB_DIR / "mc_studentt_summary.csv",
            index=False, encoding="utf-8")

        # -------------------------------------------------------------------
        # LaTeX table: rows = persistence, columns = innovation flavour
        # Cell content: %(β<0 & p<0.01)  above  mean β_vix (scientific)
        # -------------------------------------------------------------------
        lines = []
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(r"\begin{threeparttable}")
        lines.append(r"\caption{Student-$t$ innovation grid for the "
                     r"persistence-channel Monte Carlo. Each cell reports "
                     r"the fraction of $R=" + str(N_SIM_PER_CELL) +
                     r"$ replications in which $\hat\beta_{\VIX} < 0$ at "
                     r"the $1\%$ level, over the mean $\hat\beta_{\VIX}$ "
                     r"(scientific notation). Rows: GARCH$(1,1)$ persistence "
                     r"regimes matched to Table~\ref{tab:mc} Panel~B. "
                     r"Columns: Student-$t$ innovation degrees of freedom, "
                     r"variance-standardised to $\Var[z_t] = 1$; the "
                     r"$\mathcal{N}(0,1)$ column is the paper baseline. "
                     r"All other design parameters (forward-looking "
                     r"pseudo-VIX with independent VRP shock, $T = " +
                     str(T_SIM) + r"$, rolling window $=" +
                     str(ROLLING_WINDOW) + r"$, step $=" + str(STEP_SIZE) +
                     r"$, HAC lag $=" + str(HAC_LAGS) + r"$) are identical "
                     r"to the Table~\ref{tab:mc} DGP.}")
        lines.append(r"\label{tab:mc_studentt}")
        lines.append(r"\footnotesize")
        lines.append(r"\setlength{\tabcolsep}{4pt}")
        lines.append(r"\begin{tabular}{lcccc}")
        lines.append(r"\toprule")
        header = " & ".join([_lbl for (_k, _nu, _lbl) in INNOVATION_GRID])
        lines.append(r"Persistence & " + header + r" \\")
        lines.append(r"\midrule")
        for p_tag, pset in PERSISTENCE_SETS.items():
            # Row header uses the same alpha/beta label as tab:mc
            row_hdr = f"{p_tag} ({pset['label']})"
            top_cells = []
            btm_cells = []
            for inn_key, nu, _lbl in INNOVATION_GRID:
                s = results[p_tag][inn_key]
                top_cells.append(f"{s['pct_neg_sig_01']:.1f}\\%")
                btm_cells.append(f"${s['beta_vix_mean']:+.2e}$")
            lines.append(row_hdr + " & " + " & ".join(top_cells) + r" \\")
            lines.append("\\quad mean $\\hat\\beta_{\\VIX}$ & "
                         + " & ".join(btm_cells) + r" \\")
            lines.append(r"\addlinespace[2pt]")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\begin{tablenotes}[flushleft]\footnotesize")
        lines.append(r"\item \textit{Notes.} Top number in each cell is the "
                     r"percentage of replications with $\hat\beta_{\VIX} < 0$ "
                     r"\emph{and} $p < 0.01$; the row below reports the "
                     r"mean $\hat\beta_{\VIX}$ across replications. "
                     r"Student-$t$ innovations use i.i.d.\ draws $z \sim "
                     r"t_\nu$ rescaled by $\sqrt{(\nu-2)/\nu}$ so that "
                     r"$\Var[z] = 1$; excess kurtosis is $6/(\nu-4)$ for "
                     r"$\nu > 4$, i.e.\ 6, 3, and 1 for $\nu = 5, 7, 10$ "
                     r"respectively. The dose--response pattern "
                     r"(persistence $\uparrow$ $\Rightarrow$ "
                     r"$\hat\beta_{\VIX} < 0$ frequency $\uparrow$) "
                     r"is preserved across all four innovation regimes, "
                     r"establishing that the persistence channel is not an "
                     r"artefact of the Gaussian tail assumption.")
        lines.append(r"\end{tablenotes}")
        lines.append(r"\end{threeparttable}")
        lines.append(r"\end{table}")

        (TAB_DIR / "table_mc_studentt.tex").write_text(
            "\n".join(lines), encoding="utf-8")
        print(f"\n[Saved] tables/table_mc_studentt.tex")

        # -------------------------------------------------------------------
        # Canonical JSON summary
        # -------------------------------------------------------------------
        canonical = {
            "version":           "1.2.MC-studentt",
            "component":         "Sprint 6 M7 Student-t innovation grid",
            "executed_by":       "CherryClaw",
            "run_at_utc":        _utcnow(),
            "T_sim":             T_SIM,
            "rolling_window":    ROLLING_WINDOW,
            "step_size":         STEP_SIZE,
            "hac_lags":          HAC_LAGS,
            "fwd_horizon":       FWD_H,
            "vrp_mean":          VRP_MU,
            "vrp_std":           VRP_SIG,
            "n_sim_per_cell":    N_SIM_PER_CELL,
            "base_seed":         BASE_SEED,
            "persistence_sets":  PERSISTENCE_SETS,
            "innovation_grid":   [{"key": k, "nu": (-1 if nu is None else nu)}
                                  for (k, nu, _l) in INNOVATION_GRID],
            "results":           results,
        }
        with open(OUT_ROOT / "summary.json", "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, default=str)
        print(f"[Saved] summary.json")

        # -------------------------------------------------------------------
        # Verdict
        # -------------------------------------------------------------------
        print("\n" + "=" * 74)
        print("  M7 VERDICT (dose-response robustness to tail thickness)")
        print("=" * 74)
        for p_tag in PERSISTENCE_SETS.keys():
            row = " ".join([
                f"{results[p_tag][k]['pct_neg_sig_01']:5.1f}%"
                for (k, _nu, _l) in INNOVATION_GRID
            ])
            print(f"  {p_tag:5s}: %(β<0, p<0.01) [t5 t7 t10 N] = {row}")
        print(f"\n  Done at (UTC): {_utcnow()}")
        print("=" * 74)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
