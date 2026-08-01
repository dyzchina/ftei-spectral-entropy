"""
FTEI × Econometrica — Monte Carlo Simulation (v1.2.MC)
======================================================
Paper:  "Market Efficiency in the Frequency Domain: The FTEI Family"
Author: Dr. Hongjun Gou
Date:   2026-07-20

PURPOSE
-------
Independent MC validation of the FTEI-family hypothesis
    H1:  beta_vix < 0
on GARCH(1,1)-simulated data.  Real-data results could reflect
sample-specific structure; this script shows the negative
volatility-frequency link is a PROPERTY OF THE DGP, not the sample.

DESIGN
------
Panel A (main MC):
    GARCH(1,1) with (omega, alpha, beta) = (5e-6, 0.08, 0.90)
    Persistence alpha+beta = 0.98, matches empirical S&P estimates.
    T = 2000 trading days per replication (~8 years).
    N_SIM = 300 replications, distinct seeds.
    For each replication:
        (i)   simulate r_t and true sigma_t
        (ii)  build pseudo-VIX_t = sqrt(252 * sigma_t^2) * 100
        (iii) roll FTEI-M (window=252, step=5) on log|r_t|
        (iv)  HAC-regress FTEI on RV, Liq, pseudo-VIX
        (v)   store beta_vix, t, p
    Report distribution of beta_vix, %(<0), %(<0 & sig).

Panel B (parameter sensitivity):
    Three parameter sets:
        Low  persistence:  (5e-6, 0.05, 0.85)   [sum=0.90]
        Med  persistence:  (5e-6, 0.08, 0.90)   [sum=0.98] (baseline)
        High persistence:  (2e-6, 0.10, 0.895)  [sum=0.995]
    N_SIM = 100 replications per set.
    Verify robustness of "beta_vix < 0" to DGP parameters.

INDEPENDENCE STATEMENT
----------------------
This script does NOT import from ftei_main_v1_2.py or any project
module.  All kernels are re-declared to guarantee methodological
independence from the empirical pipeline.

License: Open Financial Data License v1.0 — Academic Non-Commercial Use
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
import matplotlib.pyplot as plt
from scipy.fft import fft
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
OUT_ROOT = (HERE.parent / "results_v2" / "simulation").resolve()
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"
for d in (FIG_DIR, TAB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Sampling
T_SIM = 2000           # trading days per replication
ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
EPS = 1e-8

# Monte Carlo
N_SIM_MAIN = 300       # Panel A
N_SIM_SENS = 100       # Panel B
BASE_SEED = 20260720

# GARCH parameter sets
PARAM_SETS = {
    "Low":  {"omega": 5e-6, "alpha": 0.05, "beta": 0.85, "label": "$\\alpha+\\beta=0.90$"},
    "Med":  {"omega": 5e-6, "alpha": 0.08, "beta": 0.90, "label": "$\\alpha+\\beta=0.98$"},
    "High": {"omega": 2e-6, "alpha": 0.10, "beta": 0.895, "label": "$\\alpha+\\beta=0.995$"},
}


# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, s): self.stdout.write(s); self.f.write(s); self.f.flush()
    def flush(self):    self.stdout.flush(); self.f.flush()
    def close(self):    self.f.close()


def _utcnow(): return datetime.utcnow().isoformat(timespec="seconds") + "Z"


# ─────────────────────────────────────────────────────────────
# GARCH(1,1) DGP — independent re-implementation
# ─────────────────────────────────────────────────────────────
def simulate_garch(T: int,
                   omega: float,
                   alpha: float,
                   beta: float,
                   seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (r_t, sigma_t) of length T from GARCH(1,1) with Gaussian innovations.
    Burn-in of 200 obs discarded.
    """
    rng = np.random.default_rng(seed)
    burn = 200
    N = T + burn
    z = rng.standard_normal(N)
    sigma2 = np.empty(N)
    r = np.empty(N)
    # Initialise sigma2_0 at long-run variance
    lr_var = omega / max(1.0 - alpha - beta, 1e-8)
    sigma2[0] = lr_var
    r[0] = np.sqrt(sigma2[0]) * z[0]
    for t in range(1, N):
        sigma2[t] = omega + alpha * r[t-1] ** 2 + beta * sigma2[t-1]
        r[t] = np.sqrt(sigma2[t]) * z[t]
    r = r[burn:]
    sigma = np.sqrt(sigma2[burn:])
    return r, sigma


# ─────────────────────────────────────────────────────────────
# FTEI kernel — independent re-implementation
# ─────────────────────────────────────────────────────────────
def _shannon(p: np.ndarray) -> float:
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x: np.ndarray) -> float:
    n = len(x)
    if n < 4: return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan
    p = S / tot
    H = _shannon(p)
    Hmax = np.log(len(p))
    return float(np.clip(H / (Hmax + 1e-12), 0.0, 1.0))


def ftei_M(r: np.ndarray) -> float:
    return _spectral_ftei(np.log(np.abs(r) + EPS))


# ─────────────────────────────────────────────────────────────
# Rolling FTEI + regression
# ─────────────────────────────────────────────────────────────
def rolling_ftei(r: np.ndarray) -> pd.DataFrame:
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "start_idx": s,
            "mid_idx": mid,
            "FTEI": ftei_M(r[s:s + ROLLING_WINDOW]),
        })
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


def regress_once(r: np.ndarray, sigma: np.ndarray) -> dict:
    ftei_df = rolling_ftei(r)
    vol = pd.Series(r).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(r)).rolling(ROLLING_WINDOW).mean().values
    # pseudo-VIX = annualized instantaneous sigma * 100 (%)
    pvix = np.sqrt(252.0) * sigma * 100.0

    mid_idx = ftei_df["mid_idx"].values
    y = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
    X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
    X_vix = np.array([pvix[i] for i in mid_idx], dtype=float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y, X_vol, X_liq, X_vix = y[mask], X_vol[mask], X_liq[mask], X_vix[mask]

    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    return {
        "n_obs":    int(m.nobs),
        "ftei_mean": float(y.mean()),
        "ftei_std":  float(y.std()),
        "alpha":    float(m.params[0]),
        "beta_vol": float(m.params[1]),
        "beta_liq": float(m.params[2]),
        "beta_vix": float(m.params[3]),
        "se_vix":   float(m.bse[3]),
        "t_vix":    float(m.tvalues[3]),
        "p_vix":    float(m.pvalues[3]),
        "r2":       float(m.rsquared),
    }


# ─────────────────────────────────────────────────────────────
# Monte Carlo runners
# ─────────────────────────────────────────────────────────────
def run_mc(pset: dict, n_sim: int, seed0: int, tag: str) -> pd.DataFrame:
    rows = []
    for i in range(n_sim):
        seed = seed0 + i
        r, sigma = simulate_garch(T_SIM, pset["omega"], pset["alpha"], pset["beta"], seed)
        res = regress_once(r, sigma)
        res["rep"] = i
        res["seed"] = seed
        res["tag"] = tag
        res["omega"] = pset["omega"]
        res["alpha_g"] = pset["alpha"]
        res["beta_g"] = pset["beta"]
        rows.append(res)
        if (i + 1) % 25 == 0 or (i + 1) == n_sim:
            avg = np.mean([r_["beta_vix"] for r_ in rows])
            neg = np.mean([r_["beta_vix"] < 0 for r_ in rows])
            print(f"  [{tag}] {i+1:4d}/{n_sim}  mean_beta_vix={avg:+.6e}  "
                  f"%(<0)={100*neg:.1f}")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    b = df["beta_vix"].values
    p = df["p_vix"].values
    n = len(df)
    return {
        "n_replications":       int(n),
        "beta_vix_mean":        float(b.mean()),
        "beta_vix_std":         float(b.std()),
        "beta_vix_median":      float(np.median(b)),
        "beta_vix_q05":         float(np.quantile(b, 0.05)),
        "beta_vix_q95":         float(np.quantile(b, 0.95)),
        "pct_negative":         float((b < 0).mean() * 100),
        "pct_neg_sig_01":       float(((b < 0) & (p < 0.01)).mean() * 100),
        "pct_neg_sig_05":       float(((b < 0) & (p < 0.05)).mean() * 100),
        "t_vix_mean":           float(df["t_vix"].mean()),
        "r2_mean":              float(df["r2"].mean()),
    }


# ─────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────
def plot_beta_hist(df: pd.DataFrame, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df["beta_vix"].values, bins=40, color="steelblue",
            alpha=0.85, edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.2, label="zero")
    ax.axvline(df["beta_vix"].mean(), color="black", linestyle="-",
               linewidth=1.2, label=f"mean = {df['beta_vix'].mean():+.2e}")
    ax.set_xlabel(r"$\beta_{\mathrm{vix}}$ (per replication)")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_sensitivity(all_res: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(all_res))
    labels, means, stds, q05s, q95s = [], [], [], [], []
    for tag, df in all_res.items():
        b = df["beta_vix"].values
        labels.append(f"{tag}\n({PARAM_SETS[tag]['label']})")
        means.append(b.mean())
        stds.append(b.std())
        q05s.append(np.quantile(b, 0.05))
        q95s.append(np.quantile(b, 0.95))
    means = np.array(means); q05s = np.array(q05s); q95s = np.array(q95s)
    ax.errorbar(positions, means,
                yerr=[means - q05s, q95s - means],
                fmt="o", capsize=6, color="navy", markersize=10,
                linewidth=1.5, ecolor="black")
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$\beta_{\mathrm{vix}}$ (mean, with 5–95% band)")
    ax.set_title("Panel B: GARCH parameter sensitivity of $\\beta_{\\mathrm{vix}}$")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    log_path = LOG_DIR / "run_montecarlo.log"
    tee = Tee(log_path); sys.stdout = tee

    try:
        print("=" * 74)
        print(f"  FTEI Monte Carlo (v1.2.MC) — GARCH(1,1) DGP")
        print(f"  Start (UTC): {_utcnow()}")
        print(f"  T={T_SIM}, window={ROLLING_WINDOW}, step={STEP_SIZE}, HAC lag={HAC_LAGS}")
        print("=" * 74)

        # ─── Panel A: main MC ─────────────────────────────────
        print(f"\n[Panel A] Main MC — Med persistence, N={N_SIM_MAIN}")
        df_A = run_mc(PARAM_SETS["Med"], N_SIM_MAIN, BASE_SEED, "Med-Main")
        df_A.to_csv(TAB_DIR / "mc_panelA_main.csv", index=False)
        summA = summarize(df_A)
        print(f"\n  β_vix mean = {summA['beta_vix_mean']:+.4e}  "
              f"(std = {summA['beta_vix_std']:.4e})")
        print(f"  %(<0)          = {summA['pct_negative']:.1f}")
        print(f"  %(<0 & p<0.01) = {summA['pct_neg_sig_01']:.1f}")
        print(f"  %(<0 & p<0.05) = {summA['pct_neg_sig_05']:.1f}")

        plot_beta_hist(df_A,
                       f"Panel A: Monte Carlo distribution of $\\beta_{{\\mathrm{{vix}}}}$  "
                       f"(GARCH med, N={N_SIM_MAIN})",
                       FIG_DIR / "mc_panelA_beta_vix_hist.png")
        print(f"  [Saved] figures/mc_panelA_beta_vix_hist.png")

        # ─── Panel B: parameter sensitivity ───────────────────
        print(f"\n[Panel B] Parameter sensitivity — N={N_SIM_SENS} per set")
        panelB_summ = {}
        panelB_dfs = {}
        for tag, pset in PARAM_SETS.items():
            print(f"\n  -- {tag} persistence (α={pset['alpha']}, β={pset['beta']}) --")
            df = run_mc(pset, N_SIM_SENS,
                        BASE_SEED + 10000 + hash(tag) % 1000, tag)
            panelB_dfs[tag] = df
            panelB_summ[tag] = summarize(df)
        pd.concat(panelB_dfs.values(), ignore_index=True).to_csv(
            TAB_DIR / "mc_panelB_sensitivity.csv", index=False)
        plot_sensitivity(panelB_dfs, FIG_DIR / "mc_panelB_sensitivity.png")
        print(f"\n  [Saved] figures/mc_panelB_sensitivity.png")

        # ─── LaTeX-ready summary table ────────────────────────
        tex_lines = []
        tex_lines.append(r"\begin{table}[H]")
        tex_lines.append(r"\centering")
        tex_lines.append(r"\begin{threeparttable}")
        tex_lines.append(r"\caption{Monte Carlo evidence: FTEI-M under GARCH(1,1) DGP}")
        tex_lines.append(r"\label{tab:mc}")
        tex_lines.append(r"\small")
        tex_lines.append(r"\begin{tabular}{lcccccc}")
        tex_lines.append(r"\toprule")
        tex_lines.append(r"Panel & $N_{\mathrm{sim}}$ & mean $\beta_{\VIX}$ & median & 5--95\% band & \%$(\beta<0)$ & \%$(\beta<0,\,p<0.01)$ \\")
        tex_lines.append(r"\midrule")
        tex_lines.append(
            f"A (baseline) & {summA['n_replications']} & "
            f"${summA['beta_vix_mean']:+.3e}$ & "
            f"${summA['beta_vix_median']:+.3e}$ & "
            f"$[{summA['beta_vix_q05']:+.2e},\\;{summA['beta_vix_q95']:+.2e}]$ & "
            f"{summA['pct_negative']:.1f} & "
            f"{summA['pct_neg_sig_01']:.1f} \\\\"
        )
        tex_lines.append(r"\midrule")
        tex_lines.append(r"\multicolumn{7}{l}{\textit{Panel B: parameter sensitivity}} \\")
        for tag in ("Low", "Med", "High"):
            s = panelB_summ[tag]
            p = PARAM_SETS[tag]
            tex_lines.append(
                f"{tag} ($\\alpha={p['alpha']}$, $\\beta={p['beta']}$) & "
                f"{s['n_replications']} & "
                f"${s['beta_vix_mean']:+.3e}$ & "
                f"${s['beta_vix_median']:+.3e}$ & "
                f"$[{s['beta_vix_q05']:+.2e},\\;{s['beta_vix_q95']:+.2e}]$ & "
                f"{s['pct_negative']:.1f} & "
                f"{s['pct_neg_sig_01']:.1f} \\\\"
            )
        tex_lines.append(r"\bottomrule")
        tex_lines.append(r"\end{tabular}")
        tex_lines.append(r"\begin{tablenotes}[flushleft]\footnotesize")
        tex_lines.append(r"\item \textit{Notes.} Each replication simulates $T=2000$ daily returns from "
                         r"GARCH$(1,1)$ with Gaussian innovations, computes rolling FTEI-M "
                         r"(window~$=252$, step~$=5$), and regresses on realised volatility, "
                         r"liquidity proxy, and pseudo-VIX $=\sqrt{252}\,\sigma_t\cdot 100$. "
                         r"HAC standard errors, lag $=5$.")
        tex_lines.append(r"\end{tablenotes}")
        tex_lines.append(r"\end{threeparttable}")
        tex_lines.append(r"\end{table}")
        (TAB_DIR / "table_mc.tex").write_text("\n".join(tex_lines), encoding="utf-8")
        print(f"\n  [Saved] tables/table_mc.tex")

        # ─── Canonical JSON ───────────────────────────────────
        canonical = {
            "version": "1.2.MC",
            "component": "Monte Carlo (GARCH(1,1))",
            "executed_by": "CherryClaw",
            "run_at_utc": _utcnow(),
            "T_sim": T_SIM,
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE,
            "hac_lags": HAC_LAGS,
            "base_seed": BASE_SEED,
            "panel_A": {
                "params": PARAM_SETS["Med"],
                "n_sim": N_SIM_MAIN,
                "summary": summA,
            },
            "panel_B": {
                tag: {
                    "params": PARAM_SETS[tag],
                    "n_sim": N_SIM_SENS,
                    "summary": panelB_summ[tag],
                } for tag in PARAM_SETS
            },
        }
        with open(TAB_DIR / "canonical_results_mc.json", "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, default=str)
        print(f"  [Saved] tables/canonical_results_mc.json")

        # ─── Verdict ──────────────────────────────────────────
        print("\n" + "=" * 74)
        print("  MONTE CARLO VERDICT")
        print("=" * 74)
        print(f"  Panel A: {summA['pct_negative']:.1f}% of {summA['n_replications']} "
              f"reps give β_vix < 0")
        print(f"           {summA['pct_neg_sig_01']:.1f}% give β_vix < 0 AND p < 0.01")
        for tag in ("Low", "Med", "High"):
            s = panelB_summ[tag]
            print(f"  Panel B [{tag}]: {s['pct_negative']:.1f}% negative, "
                  f"mean = {s['beta_vix_mean']:+.3e}")
        verdict = "✅ H1 CONFIRMED by MC" if summA["pct_negative"] > 70 else "⚠️ H1 partial"
        print(f"\n  {verdict}")
        print(f"\n  Done at (UTC): {_utcnow()}")
        print("=" * 74)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
