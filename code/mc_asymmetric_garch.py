"""
mc_asymmetric_garch.py — Sprint 2B / B4: MC with EGARCH + GJR-GARCH DGPs
=========================================================================

Extends the GARCH(1,1) Monte Carlo of Section 5.2 by replacing the
data-generating process with two asymmetric alternatives, holding the
forward-looking pseudo-VIX and regression pipeline fixed:

  * EGARCH(1,1)     (Nelson 1991) — captures the leverage effect via
                    an asymmetric response of log-variance to z_{t-1}.
  * GJR-GARCH(1,1)  (Glosten-Jagannathan-Runkle 1993) — captures the
                    leverage effect via an indicator on negative shocks.

Each DGP is calibrated to three persistence regimes:
  Low  ≈ 0.90,  Med ≈ 0.98,  High ≈ 0.995.

We recompute rolling FTEI-M and the four-variable HAC regression on
each replication and report the same statistics as the baseline MC
(mean β_vix, %<0, %<0 & p<0.01, mean t, R²), so the referee can
directly compare with Table 5.

Output:
  results_v2/simulation_asym/tables/table_mc_asym.tex
  results_v2/simulation_asym/summary.json
  results_v2/simulation_asym/logs/run.log

Author  : CherryClaw (Claude Opus 4.7), 2026-07-20
"""
from __future__ import annotations

import sys
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.fft import fft

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT_ROOT = (HERE.parent / "results_v2" / "simulation_asym").resolve()
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
(OUT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
LOG = OUT_ROOT / "logs" / "run.log"

T_SIM = 2200
ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
EPS = 1e-8
FWD_H = 21
VRP_MU = 2.0
VRP_SIG = 2.0

N_SIM = 100         # per (DGP, persistence) cell
BASE_SEED = 20260720


def log(msg: str) -> None:
    line = f"[{datetime.utcnow().isoformat(timespec='seconds')}Z] {msg}"
    print(line)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ─────────────────────────────────────────────────────────────────
# DGPs
# ─────────────────────────────────────────────────────────────────
def simulate_garch(T, omega, alpha, beta, seed):
    rng = np.random.default_rng(seed)
    burn = 200
    N = T + burn
    z = rng.standard_normal(N)
    sigma2 = np.empty(N); r = np.empty(N)
    lr_var = omega / max(1.0 - alpha - beta, 1e-8)
    sigma2[0] = lr_var
    r[0] = np.sqrt(sigma2[0]) * z[0]
    for t in range(1, N):
        sigma2[t] = omega + alpha * r[t-1] ** 2 + beta * sigma2[t-1]
        r[t] = np.sqrt(sigma2[t]) * z[t]
    return r[burn:]


def simulate_egarch(T, omega, alpha, gamma_lev, beta, seed):
    """EGARCH(1,1): log σ²_t = ω + α(|z_{t-1}| - E|z|) + γ z_{t-1} + β log σ²_{t-1}"""
    rng = np.random.default_rng(seed)
    burn = 200
    N = T + burn
    z = rng.standard_normal(N)
    E_abs_z = np.sqrt(2.0 / np.pi)
    log_sigma2 = np.empty(N); r = np.empty(N)
    lr_log_var = omega / max(1.0 - beta, 1e-8)
    log_sigma2[0] = lr_log_var
    r[0] = np.exp(log_sigma2[0] / 2.0) * z[0]
    for t in range(1, N):
        z_prev = z[t-1]
        log_sigma2[t] = (omega
                         + alpha * (abs(z_prev) - E_abs_z)
                         + gamma_lev * z_prev
                         + beta * log_sigma2[t-1])
        log_sigma2[t] = np.clip(log_sigma2[t], -30.0, 5.0)   # numerical guard
        r[t] = np.exp(log_sigma2[t] / 2.0) * z[t]
    return r[burn:]


def simulate_gjr(T, omega, alpha, gamma_lev, beta, seed):
    """GJR-GARCH: σ²_t = ω + α r²_{t-1} + γ r²_{t-1} 1{r_{t-1}<0} + β σ²_{t-1}"""
    rng = np.random.default_rng(seed)
    burn = 200
    N = T + burn
    z = rng.standard_normal(N)
    sigma2 = np.empty(N); r = np.empty(N)
    # Persistence ≈ α + β + γ/2 (symmetric distribution)
    persist = alpha + beta + gamma_lev / 2.0
    lr_var = omega / max(1.0 - persist, 1e-8)
    sigma2[0] = lr_var
    r[0] = np.sqrt(sigma2[0]) * z[0]
    for t in range(1, N):
        neg = 1.0 if r[t-1] < 0 else 0.0
        sigma2[t] = (omega
                     + alpha * r[t-1] ** 2
                     + gamma_lev * r[t-1] ** 2 * neg
                     + beta * sigma2[t-1])
        r[t] = np.sqrt(sigma2[t]) * z[t]
    return r[burn:]


# ─────────────────────────────────────────────────────────────────
# Pseudo-VIX (forward-looking, same as v2)
# ─────────────────────────────────────────────────────────────────
def build_pseudo_vix_fwd(r, seed):
    rng = np.random.default_rng(seed + 99991)
    T = len(r)
    pvix = np.full(T, np.nan)
    for t in range(T - FWD_H):
        sigma_fwd = np.std(r[t + 1: t + 1 + FWD_H], ddof=1)
        pvix[t] = 100.0 * np.sqrt(252.0) * sigma_fwd
    vrp = VRP_MU + VRP_SIG * rng.standard_normal(T)
    return pvix + vrp


# ─────────────────────────────────────────────────────────────────
# FTEI-M
# ─────────────────────────────────────────────────────────────────
def _spectral_ftei(x):
    n = len(x)
    if n < 4: return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan
    p = S / tot; p = p[p > 0]
    H = -float(np.sum(p * np.log(p)))
    return float(np.clip(H / (np.log(n // 2) + 1e-12), 0.0, 1.0))


def ftei_M(r): return _spectral_ftei(np.log(np.abs(r) + EPS))


def rolling_ftei(r):
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        rows.append({"start_idx": s, "mid_idx": mid,
                     "FTEI": ftei_M(r[s:s + ROLLING_WINDOW])})
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


def regress_once(r, seed):
    ftei_df = rolling_ftei(r)
    vol = pd.Series(r).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(r)).rolling(ROLLING_WINDOW).mean().values
    pvix = build_pseudo_vix_fwd(r, seed)
    mid = ftei_df["mid_idx"].values
    y = ftei_df["FTEI"].values.astype(float)
    Xv = np.array([vol[i] for i in mid]); Xl = np.array([liq[i] for i in mid])
    Xx = np.array([pvix[i] for i in mid])
    mask = ~(np.isnan(y) | np.isnan(Xv) | np.isnan(Xl) | np.isnan(Xx))
    y, Xv, Xl, Xx = y[mask], Xv[mask], Xl[mask], Xx[mask]
    if len(y) < 30:
        return None
    X = sm.add_constant(np.column_stack([Xv, Xl, Xx]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return {
        "beta_vix": float(m.params[3]), "se_vix": float(m.bse[3]),
        "t_vix": float(m.tvalues[3]), "p_vix": float(m.pvalues[3]),
        "r2": float(m.rsquared),
        "n": int(m.nobs),
    }


# ─────────────────────────────────────────────────────────────────
# Parameter sets
# ─────────────────────────────────────────────────────────────────
GARCH_PSETS = {
    "Low":  dict(omega=5e-6, alpha=0.05, beta=0.85,   persistence=0.90),
    "Med":  dict(omega=5e-6, alpha=0.08, beta=0.90,   persistence=0.98),
    "High": dict(omega=2e-6, alpha=0.10, beta=0.895,  persistence=0.995),
}

EGARCH_PSETS = {
    "Low":  dict(omega=-0.90, alpha=0.15, gamma=-0.08, beta=0.90,  persistence=0.90),
    "Med":  dict(omega=-0.45, alpha=0.15, gamma=-0.10, beta=0.95,  persistence=0.95),
    "High": dict(omega=-0.05, alpha=0.10, gamma=-0.08, beta=0.995, persistence=0.995),
}

GJR_PSETS = {
    "Low":  dict(omega=5e-6, alpha=0.02, gamma=0.06, beta=0.85,   persistence=0.90),
    "Med":  dict(omega=5e-6, alpha=0.04, gamma=0.08, beta=0.90,   persistence=0.98),
    "High": dict(omega=2e-6, alpha=0.05, gamma=0.10, beta=0.895,  persistence=0.995),
}


def run_cell(dgp_name: str, regime: str, pset: dict, n_sim: int, seed0: int):
    rows = []
    for i in range(n_sim):
        seed = seed0 + i
        if dgp_name == "GARCH":
            r = simulate_garch(T_SIM, pset["omega"], pset["alpha"],
                               pset["beta"], seed)
        elif dgp_name == "EGARCH":
            r = simulate_egarch(T_SIM, pset["omega"], pset["alpha"],
                                pset["gamma"], pset["beta"], seed)
        else:  # GJR
            r = simulate_gjr(T_SIM, pset["omega"], pset["alpha"],
                             pset["gamma"], pset["beta"], seed)
        res = regress_once(r, seed)
        if res is None: continue
        res["rep"] = i; res["seed"] = seed
        res["dgp"] = dgp_name; res["regime"] = regime
        rows.append(res)
    df = pd.DataFrame(rows)
    b = df["beta_vix"].values; p = df["p_vix"].values
    summ = {
        "dgp": dgp_name, "regime": regime,
        "persistence_target": pset["persistence"],
        "n_ok": int(len(df)),
        "beta_vix_mean":     float(b.mean()),
        "beta_vix_median":   float(np.median(b)),
        "beta_vix_q05":      float(np.quantile(b, 0.05)),
        "beta_vix_q95":      float(np.quantile(b, 0.95)),
        "t_vix_mean":        float(df["t_vix"].mean()),
        "pct_negative":      float((b < 0).mean() * 100),
        "pct_neg_sig_01":    float(((b < 0) & (p < 0.01)).mean() * 100),
        "pct_neg_sig_05":    float(((b < 0) & (p < 0.05)).mean() * 100),
        "r2_mean":           float(df["r2"].mean()),
    }
    return summ, df


# ─────────────────────────────────────────────────────────────────
# LaTeX table
# ─────────────────────────────────────────────────────────────────
def emit_table(all_summ: list, path: Path):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Monte Carlo evidence under asymmetric "
                 r"volatility DGPs. GARCH(1,1) is the baseline of "
                 r"Section~\ref{sec:mc}; EGARCH(1,1) \citep{Nelson1991} "
                 r"and GJR-GARCH \citep{GlostenJagannathanRunkle1993} "
                 r"add a leverage effect. All three DGPs are calibrated "
                 r"to persistence $\rho \in \{0.90,\,0.98,\,0.995\}$. "
                 r"Forward-looking pseudo-VIX construction and "
                 r"regression pipeline are held fixed. Each cell "
                 r"averages over $n=" + str(N_SIM) + r"$ replications.}")
    lines.append(r"\label{tab:mc_asym}")
    lines.append(r"\begin{tabular}{llcccccc}")
    lines.append(r"\hline\hline")
    lines.append(r"DGP & Regime & $\rho$ & $\bar{\hat\beta}_{\VIX}$ "
                 r"& $Q_{05}$ & $Q_{95}$ & $\%\hat\beta<0$ "
                 r"& $\%\hat\beta<0,\,p<.01$ \\")
    lines.append(r"\hline")
    for s in all_summ:
        lines.append(f"{s['dgp']} & {s['regime']} & {s['persistence_target']:.3f} "
                     f"& {s['beta_vix_mean']:+.4e} "
                     f"& {s['beta_vix_q05']:+.4e} "
                     f"& {s['beta_vix_q95']:+.4e} "
                     f"& {s['pct_negative']:.1f} "
                     f"& {s['pct_neg_sig_01']:.1f} " + r"\\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main():
    if LOG.exists(): LOG.unlink()
    log("=" * 60)
    log("Sprint 2B / B4: MC with EGARCH + GJR-GARCH (leverage effect)")
    log("=" * 60)

    all_summ = []
    seed = BASE_SEED
    for dgp_name, psets in [("GARCH", GARCH_PSETS),
                            ("EGARCH", EGARCH_PSETS),
                            ("GJR", GJR_PSETS)]:
        for regime in ("Low", "Med", "High"):
            log(f">>> {dgp_name} / {regime} "
                f"(persistence={psets[regime]['persistence']:.3f})")
            summ, _ = run_cell(dgp_name, regime, psets[regime], N_SIM, seed)
            log(f"    mean β_vix={summ['beta_vix_mean']:+.4e}  "
                f"pct(<0)={summ['pct_negative']:.1f}  "
                f"pct(<0,p<.01)={summ['pct_neg_sig_01']:.1f}")
            all_summ.append(summ)
            seed += N_SIM + 1

    emit_table(all_summ, OUT_ROOT / "tables" / "table_mc_asym.tex")
    (OUT_ROOT / "summary.json").write_text(
        json.dumps({
            "utc_completed": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "n_sim_per_cell": N_SIM,
            "T_sim": T_SIM,
            "results": all_summ,
        }, indent=2, default=str),
        encoding="utf-8",
    )
    log(f"\n[OK] Table → {OUT_ROOT/'tables/table_mc_asym.tex'}")
    log(f"[OK] Summary → {OUT_ROOT/'summary.json'}")


if __name__ == "__main__":
    main()
