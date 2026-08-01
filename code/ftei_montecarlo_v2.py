"""
FTEI × Econometrica — Monte Carlo Simulation v2 (v1.2.MC-fwd)
=============================================================
Paper:  "Market Efficiency in the Frequency Domain: The FTEI Family"
Author: Dr. Hongjun Gou
Date:   2026-07-20

DGP IMPROVEMENT OVER v1
-----------------------
v1 used a contemporaneous pseudo-VIX = sqrt(252) * sigma_t * 100.
Because sigma_t and realised volatility (RV_t = std of returns over
the past 252 days) are near-collinear, β_vol absorbs the volatility
information and β_vix cannot be independently identified.

v2 constructs a FORWARD-LOOKING pseudo-VIX consistent with the
economic content of the CBOE VIX (a 30-day forward implied vol
plus variance risk premium):

    sigma_fwd_t = std( r_{t+1}, ..., r_{t+21} )                 (21-day forward)
    pseudo-VIX_t = 100 * sqrt(252) * sigma_fwd_t + VRP_t         (in vol %)
    VRP_t ~ N(mu_vrp, sig_vrp^2)                                  (independent shock)

Empirical VIX averages ~19% with std ~8%; VRP has mean ~2% and std ~2%
in the literature (Bekaert-Hoerova 2014, Bollerslev-Tauchen-Zhou 2009).
We set mu_vrp = 2.0, sig_vrp = 2.0.

The independent VRP noise breaks the collinearity between VIX and RV,
giving β_vix a chance to be independently identified.

INDEPENDENCE STATEMENT
----------------------
Kernels re-declared for methodological independence from ftei_main_v1_2.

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

T_SIM = 2200            # a bit longer so 21-day forward is well-defined
ROLLING_WINDOW = 252
STEP_SIZE = 5
HAC_LAGS = 5
EPS = 1e-8
FWD_H = 21              # 30-calendar-day ~ 21 trading-day forward
VRP_MU = 2.0            # variance risk premium mean (vol pts)
VRP_SIG = 2.0           # VRP std

N_SIM_MAIN = 300
N_SIM_SENS = 100
BASE_SEED = 20260720

PARAM_SETS = {
    "Low":  {"omega": 5e-6, "alpha": 0.05, "beta": 0.85, "label": "alpha+beta=0.90"},
    "Med":  {"omega": 5e-6, "alpha": 0.08, "beta": 0.90, "label": "alpha+beta=0.98"},
    "High": {"omega": 2e-6, "alpha": 0.10, "beta": 0.895, "label": "alpha+beta=0.995"},
}


class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, s): self.stdout.write(s); self.f.write(s); self.f.flush()
    def flush(self):    self.stdout.flush(); self.f.flush()
    def close(self):    self.f.close()


def _utcnow(): return datetime.utcnow().isoformat(timespec="seconds") + "Z"


# ─────────────────────────────────────────────────────────────
# GARCH(1,1) DGP
# ─────────────────────────────────────────────────────────────
def simulate_garch(T: int, omega: float, alpha: float, beta: float,
                   seed: int) -> Tuple[np.ndarray, np.ndarray]:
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
    return r[burn:], np.sqrt(sigma2[burn:])


# ─────────────────────────────────────────────────────────────
# Forward-looking pseudo-VIX
# ─────────────────────────────────────────────────────────────
def build_pseudo_vix_fwd(r: np.ndarray, seed: int) -> np.ndarray:
    """
    Forward realised vol over next FWD_H days + independent VRP noise.
    For t near the tail (t > T - FWD_H), use available future window;
    the regression later drops those anyway via rolling window alignment.
    """
    rng = np.random.default_rng(seed + 99991)
    T = len(r)
    pvix = np.full(T, np.nan)
    for t in range(T - FWD_H):
        sigma_fwd = np.std(r[t + 1: t + 1 + FWD_H], ddof=1)
        pvix[t] = 100.0 * np.sqrt(252.0) * sigma_fwd
    # Independent VRP shock
    vrp = VRP_MU + VRP_SIG * rng.standard_normal(T)
    return pvix + vrp


# ─────────────────────────────────────────────────────────────
# FTEI kernel
# ─────────────────────────────────────────────────────────────
def _shannon(p): p = p[p > 0]; return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x: np.ndarray) -> float:
    n = len(x)
    if n < 4: return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan
    p = S / tot
    return float(np.clip(_shannon(p) / (np.log(len(p)) + 1e-12), 0.0, 1.0))


def ftei_M(r): return _spectral_ftei(np.log(np.abs(r) + EPS))


# ─────────────────────────────────────────────────────────────
# Rolling + regression
# ─────────────────────────────────────────────────────────────
def rolling_ftei(r: np.ndarray) -> pd.DataFrame:
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        rows.append({"start_idx": s, "mid_idx": mid,
                     "FTEI": ftei_M(r[s:s + ROLLING_WINDOW])})
    return pd.DataFrame(rows).dropna(subset=["FTEI"]).reset_index(drop=True)


def regress_once(r: np.ndarray, seed: int) -> dict:
    ftei_df = rolling_ftei(r)
    vol = pd.Series(r).rolling(ROLLING_WINDOW).std().values
    liq = pd.Series(np.abs(r)).rolling(ROLLING_WINDOW).mean().values
    pvix = build_pseudo_vix_fwd(r, seed)

    mid_idx = ftei_df["mid_idx"].values
    y = ftei_df["FTEI"].values.astype(float)
    X_vol = np.array([vol[i] for i in mid_idx], dtype=float)
    X_liq = np.array([liq[i] for i in mid_idx], dtype=float)
    X_vix = np.array([pvix[i] for i in mid_idx], dtype=float)

    mask = ~(np.isnan(y) | np.isnan(X_vol) | np.isnan(X_liq) | np.isnan(X_vix))
    y, X_vol, X_liq, X_vix = y[mask], X_vol[mask], X_liq[mask], X_vix[mask]

    X = sm.add_constant(np.column_stack([X_vol, X_liq, X_vix]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    # Also record the correlation between X_vol and X_vix as a health check
    corr_vv = float(np.corrcoef(X_vol, X_vix)[0, 1])
    return {
        "n_obs":    int(m.nobs),
        "ftei_mean": float(y.mean()), "ftei_std": float(y.std()),
        "alpha":    float(m.params[0]),
        "beta_vol": float(m.params[1]),
        "beta_liq": float(m.params[2]),
        "beta_vix": float(m.params[3]),
        "se_vix":   float(m.bse[3]),
        "t_vix":    float(m.tvalues[3]),
        "p_vix":    float(m.pvalues[3]),
        "r2":       float(m.rsquared),
        "corr_RV_VIX": corr_vv,
    }


def run_mc(pset: dict, n_sim: int, seed0: int, tag: str) -> pd.DataFrame:
    rows = []
    for i in range(n_sim):
        seed = seed0 + i
        r, sigma = simulate_garch(T_SIM, pset["omega"], pset["alpha"], pset["beta"], seed)
        res = regress_once(r, seed)
        res.update({"rep": i, "seed": seed, "tag": tag,
                    "omega": pset["omega"], "alpha_g": pset["alpha"],
                    "beta_g": pset["beta"]})
        rows.append(res)
        if (i + 1) % 25 == 0 or (i + 1) == n_sim:
            avg = np.mean([r_["beta_vix"] for r_ in rows])
            neg = np.mean([r_["beta_vix"] < 0 for r_ in rows])
            sig01 = np.mean([r_["beta_vix"] < 0 and r_["p_vix"] < 0.01 for r_ in rows])
            corr = np.mean([r_["corr_RV_VIX"] for r_ in rows])
            print(f"  [{tag}] {i+1:4d}/{n_sim}  mean_bvix={avg:+.4e}  "
                  f"pct(<0)={100*neg:.1f}  pct(<0,p<.01)={100*sig01:.1f}  "
                  f"corr(RV,VIX)={corr:.3f}")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    b = df["beta_vix"].values; p = df["p_vix"].values
    return {
        "n_replications":  int(len(df)),
        "beta_vix_mean":   float(b.mean()),
        "beta_vix_std":    float(b.std()),
        "beta_vix_median": float(np.median(b)),
        "beta_vix_q05":    float(np.quantile(b, 0.05)),
        "beta_vix_q95":    float(np.quantile(b, 0.95)),
        "pct_negative":    float((b < 0).mean() * 100),
        "pct_neg_sig_01":  float(((b < 0) & (p < 0.01)).mean() * 100),
        "pct_neg_sig_05":  float(((b < 0) & (p < 0.05)).mean() * 100),
        "t_vix_mean":      float(df["t_vix"].mean()),
        "r2_mean":         float(df["r2"].mean()),
        "corr_RV_VIX_mean":float(df["corr_RV_VIX"].mean()),
    }


# ─────────────────────────────────────────────────────────────
# Plots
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
    plt.tight_layout(); plt.savefig(out_path, dpi=200, bbox_inches="tight"); plt.close()


def plot_sensitivity(all_res: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(all_res))
    labels, means, q05s, q95s = [], [], [], []
    for tag, df in all_res.items():
        b = df["beta_vix"].values
        labels.append(f"{tag}\n({PARAM_SETS[tag]['label']})")
        means.append(b.mean())
        q05s.append(np.quantile(b, 0.05))
        q95s.append(np.quantile(b, 0.95))
    means = np.array(means); q05s = np.array(q05s); q95s = np.array(q95s)
    ax.errorbar(positions, means, yerr=[means - q05s, q95s - means],
                fmt="o", capsize=6, color="navy", markersize=10,
                linewidth=1.5, ecolor="black")
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xticks(positions); ax.set_xticklabels(labels)
    ax.set_ylabel(r"$\beta_{\mathrm{vix}}$ (mean, 5-95% band)")
    ax.set_title("Panel B (v2, forward-looking VIX): parameter sensitivity")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(out_path, dpi=200, bbox_inches="tight"); plt.close()


# ─────────────────────────────────────────────────────────────
# LaTeX
# ─────────────────────────────────────────────────────────────
def latex_table(summA: dict, panelB_summ: dict, out_path: Path):
    L = []
    L.append(r"\begin{table}[H]")
    L.append(r"\centering")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{Monte Carlo evidence: FTEI-M under GARCH(1,1) DGP with forward-looking pseudo-VIX}")
    L.append(r"\label{tab:mc}")
    L.append(r"\small")
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r"Panel & $N_{\mathrm{sim}}$ & mean $\beta_{\VIX}$ & median & 5--95\% band & \%$(\beta<0)$ & \%$(\beta<0,\,p<0.01)$ \\")
    L.append(r"\midrule")
    L.append(
        f"A (baseline) & {summA['n_replications']} & "
        f"${summA['beta_vix_mean']:+.3e}$ & "
        f"${summA['beta_vix_median']:+.3e}$ & "
        f"$[{summA['beta_vix_q05']:+.2e},\\;{summA['beta_vix_q95']:+.2e}]$ & "
        f"{summA['pct_negative']:.1f} & "
        f"{summA['pct_neg_sig_01']:.1f} \\\\"
    )
    L.append(r"\midrule")
    L.append(r"\multicolumn{7}{l}{\textit{Panel B: parameter sensitivity}} \\")
    for tag in ("Low", "Med", "High"):
        s = panelB_summ[tag]; p = PARAM_SETS[tag]
        L.append(
            f"{tag} ($\\alpha={p['alpha']}$, $\\beta={p['beta']}$) & "
            f"{s['n_replications']} & "
            f"${s['beta_vix_mean']:+.3e}$ & "
            f"${s['beta_vix_median']:+.3e}$ & "
            f"$[{s['beta_vix_q05']:+.2e},\\;{s['beta_vix_q95']:+.2e}]$ & "
            f"{s['pct_negative']:.1f} & "
            f"{s['pct_neg_sig_01']:.1f} \\\\"
        )
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    L.append(r"\item \textit{Notes.} Each replication simulates $T=2200$ daily returns from "
             r"GARCH$(1,1)$ with Gaussian innovations. Pseudo-VIX at date $t$ is "
             r"$100\sqrt{252}\,\hat\sigma_{t,t+21}+\mathrm{VRP}_t$, with "
             r"$\hat\sigma_{t,t+21}$ the sample standard deviation of "
             r"$r_{t+1},\dots,r_{t+21}$ and "
             r"$\mathrm{VRP}_t\sim\mathcal{N}(2.0,\,2.0^2)$ an independent "
             r"variance risk premium shock. HAC standard errors, lag~$=5$.")
    L.append(r"\end{tablenotes}")
    L.append(r"\end{threeparttable}")
    L.append(r"\end{table}")
    out_path.write_text("\n".join(L), encoding="utf-8")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    log_path = LOG_DIR / "run_montecarlo_v2.log"
    tee = Tee(log_path); sys.stdout = tee
    try:
        print("=" * 74)
        print(f"  FTEI Monte Carlo v2 (v1.2.MC-fwd) - GARCH(1,1) DGP + forward VIX")
        print(f"  Start (UTC): {_utcnow()}")
        print(f"  T={T_SIM}, window={ROLLING_WINDOW}, step={STEP_SIZE}, HAC lag={HAC_LAGS}")
        print(f"  Forward horizon: {FWD_H} days.  VRP ~ N({VRP_MU}, {VRP_SIG}^2)")
        print("=" * 74)

        # Panel A
        print(f"\n[Panel A] Main MC (Med persistence, N={N_SIM_MAIN})")
        df_A = run_mc(PARAM_SETS["Med"], N_SIM_MAIN, BASE_SEED, "Med-Main")
        df_A.to_csv(TAB_DIR / "mc_v2_panelA_main.csv", index=False)
        summA = summarize(df_A)
        print(f"\n  beta_vix mean = {summA['beta_vix_mean']:+.4e}  "
              f"(std = {summA['beta_vix_std']:.4e})")
        print(f"  pct(<0)          = {summA['pct_negative']:.1f}")
        print(f"  pct(<0 & p<0.01) = {summA['pct_neg_sig_01']:.1f}")
        print(f"  pct(<0 & p<0.05) = {summA['pct_neg_sig_05']:.1f}")
        print(f"  mean corr(RV, VIX) = {summA['corr_RV_VIX_mean']:.3f}")

        plot_beta_hist(df_A,
                       f"Panel A (v2, forward VIX): MC distribution of $\\beta_{{\\mathrm{{vix}}}}$  "
                       f"(N={N_SIM_MAIN})",
                       FIG_DIR / "mc_v2_panelA_beta_vix_hist.png")

        # Panel B
        print(f"\n[Panel B] Parameter sensitivity, N={N_SIM_SENS} per set")
        panelB_summ = {}; panelB_dfs = {}
        for tag, pset in PARAM_SETS.items():
            print(f"\n  -- {tag} persistence (a={pset['alpha']}, b={pset['beta']}) --")
            df = run_mc(pset, N_SIM_SENS, BASE_SEED + 10000 + hash(tag) % 1000, tag)
            panelB_dfs[tag] = df; panelB_summ[tag] = summarize(df)
        pd.concat(panelB_dfs.values(), ignore_index=True).to_csv(
            TAB_DIR / "mc_v2_panelB_sensitivity.csv", index=False)
        plot_sensitivity(panelB_dfs, FIG_DIR / "mc_v2_panelB_sensitivity.png")

        # LaTeX
        latex_table(summA, panelB_summ, TAB_DIR / "table_mc.tex")
        print(f"\n  [Saved] tables/table_mc.tex")

        # Canonical JSON
        canonical = {
            "version": "1.2.MC-fwd",
            "component": "Monte Carlo v2 with forward-looking pseudo-VIX",
            "executed_by": "CherryClaw",
            "run_at_utc": _utcnow(),
            "T_sim": T_SIM,
            "forward_horizon": FWD_H,
            "vrp_mu": VRP_MU, "vrp_sig": VRP_SIG,
            "rolling_window": ROLLING_WINDOW,
            "step_size": STEP_SIZE, "hac_lags": HAC_LAGS,
            "base_seed": BASE_SEED,
            "panel_A": {"params": PARAM_SETS["Med"], "n_sim": N_SIM_MAIN,
                        "summary": summA},
            "panel_B": {tag: {"params": PARAM_SETS[tag], "n_sim": N_SIM_SENS,
                              "summary": panelB_summ[tag]} for tag in PARAM_SETS},
        }
        with open(TAB_DIR / "canonical_results_mc.json", "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, default=str)
        print(f"  [Saved] tables/canonical_results_mc.json")

        # Verdict (ASCII-only to avoid GBK crash)
        print("\n" + "=" * 74)
        print("  MONTE CARLO v2 VERDICT")
        print("=" * 74)
        print(f"  Panel A: {summA['pct_negative']:.1f}% of {summA['n_replications']} "
              f"reps give beta_vix < 0")
        print(f"           {summA['pct_neg_sig_01']:.1f}% give beta_vix < 0 AND p < 0.01")
        for tag in ("Low", "Med", "High"):
            s = panelB_summ[tag]
            print(f"  Panel B [{tag}]: {s['pct_negative']:.1f}% negative, "
                  f"{s['pct_neg_sig_01']:.1f}% (neg & sig 1%), "
                  f"corr(RV,VIX)={s['corr_RV_VIX_mean']:.3f}")
        verdict = "[H1 CONFIRMED by MC v2]" if summA["pct_neg_sig_01"] > 70 else \
                  "[H1 partial - need review]"
        print(f"\n  {verdict}")
        print(f"\n  Done at (UTC): {_utcnow()}")
        print("=" * 74)

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
