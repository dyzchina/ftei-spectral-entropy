"""
D6 — Persistence Monte Carlo with LAGGED, HETEROSKEDASTIC pseudo-VIX
=====================================================================

Reproducibility package v1.0 (round R5).

Anchored to: section5_empirical.tex §5.4 'The Persistence Channel' and
mc_asymmetric_garch.py (which uses a FORWARD-LOOKING pseudo-VIX plus an
i.i.d. VRP shock).  A natural referee criticism is that the forward
construction manufactures the negative sign: the pseudo-VIX literally
knows the future variance state, which is coincident-by-construction
with the FTEI computed on the same trailing window.

D6 tests robustness to this concern by switching to a *lagged*,
*heteroskedastic* pseudo-VIX construction that does NOT peek forward:

    log(pvix_t) = phi * log(pvix_{t-1})
                + gamma * log(sigma_{t-1}^2)      # backward-looking!
                + kappa * eps_{VIX,t}
    eps_{VIX,t} ~ N(0, 1) * xi_t                  # scaled by lagged sigma
    xi_t        = 0.5 + 0.5 * sigma_{t-1} / mean_{sigma}

This resembles an AR(1)-in-log-implied-vol with a heteroskedastic
innovation whose variance follows the conditional GARCH volatility
level.  It is entirely backward-looking; the negative sign on the
Monte Carlo regression, if any, cannot be a mechanical artefact of
peeking forward.

We run the same three-persistence-level grid
    alpha + beta in {0.90, 0.98, 0.995}
with n_sim = 200 replications per cell and record the fraction of
replications where hat_beta_vix < 0 at the 1% level.

Output: OS Section S.3 Table `tab:mc_pseudo_vix_lagged`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import fft
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "robustness" / "mc_pseudo_vix_lagged"
TABLE_DIR = OUT_DIR / "tables"
LOG_DIR = OUT_DIR / "logs"

for d in (TABLE_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


T_SIM = 4000              # ~ 16 years of daily simulated data
WINDOW = 252
STEP = 5
HAC_LAGS = 5
EPS = 1e-8
N_SIM = 200

# GARCH persistence grid — same as mc_asymmetric_garch.py
GRID = [
    {"tag": "low",  "alpha": 0.05, "beta": 0.85, "omega": 1e-5},   # 0.90
    {"tag": "mid",  "alpha": 0.08, "beta": 0.90, "omega": 5e-6},   # 0.98
    {"tag": "high", "alpha": 0.10, "beta": 0.895, "omega": 2e-6},  # 0.995
]

# Lagged pseudo-VIX AR(1) parameters
PHI   = 0.90    # AR(1) persistence in log(pvix)
GAMMA = 0.10    # loading on lagged log(sigma^2)
KAPPA = 0.06    # innovation scale
BASE_LOGVIX = np.log(20.0)  # steady-state pvix ~ 20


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
    return r[burn:], np.sqrt(sigma2[burn:])


def build_pseudo_vix_lagged(sigma: np.ndarray, seed: int) -> np.ndarray:
    """
    Lagged AR(1)-in-log heteroskedastic pseudo-VIX.
    pvix_t depends only on {sigma_{s}, pvix_{s-1} : s <= t-1}.
    """
    rng = np.random.default_rng(seed + 22222)
    T = len(sigma)
    sigma_mean = float(sigma.mean())
    log_pvix = np.empty(T)
    log_pvix[0] = BASE_LOGVIX
    for t in range(1, T):
        xi = 0.5 + 0.5 * (sigma[t-1] / sigma_mean)  # heteroskedastic scale
        innov = KAPPA * xi * rng.standard_normal()
        log_pvix[t] = ((1.0 - PHI - GAMMA) * BASE_LOGVIX
                       + PHI * log_pvix[t-1]
                       + GAMMA * np.log(sigma[t-1] ** 2 + EPS)
                       + innov)
    return np.exp(log_pvix)


def _shannon(p): p = p[p > 0]; return -float(np.sum(p * np.log(p)))


def _spectral_ftei(x):
    n = len(x)
    if n < 4: return np.nan
    x = x - np.mean(x)
    R = fft(x)
    S = np.abs(R[:n // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12: return np.nan
    p = S / tot
    return float(np.clip(_shannon(p) / (np.log(len(p)) + 1e-12), 0.0, 1.0))


def ftei_M(r):
    return _spectral_ftei(np.log(np.abs(r) + EPS))


def rolling_ftei(r):
    rows = []
    for s in range(0, len(r) - WINDOW + 1, STEP):
        mid = s + WINDOW // 2
        val = ftei_M(r[s:s + WINDOW])
        if np.isfinite(val):
            rows.append((s, mid, val))
    return pd.DataFrame(rows, columns=["start_idx", "mid_idx", "FTEI"])


def regress_once(r, sigma, seed):
    ftei_df = rolling_ftei(r)
    vol = pd.Series(r).rolling(WINDOW).std().values
    liq = pd.Series(np.abs(r)).rolling(WINDOW).mean().values
    pvix = build_pseudo_vix_lagged(sigma, seed)
    mid = ftei_df["mid_idx"].values
    y = ftei_df["FTEI"].values.astype(float)
    Xv = vol[mid]; Xl = liq[mid]; Xp = pvix[mid]
    mask = ~(np.isnan(y) | np.isnan(Xv) | np.isnan(Xl) | np.isnan(Xp))
    y, Xv, Xl, Xp = y[mask], Xv[mask], Xl[mask], Xp[mask]
    if y.size < 30:
        return None
    X = sm.add_constant(np.column_stack([Xv, Xl, Xp]))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return {
        "beta_vix": float(m.params[3]),
        "se_vix":   float(m.bse[3]),
        "t_vix":    float(m.tvalues[3]),
        "p_vix":    float(m.pvalues[3]),
        "corr_RV_pvix": float(np.corrcoef(Xv, Xp)[0, 1]),
    }


def run_cell(pset, n_sim, seed0):
    results = []
    for i in range(n_sim):
        seed = seed0 + i
        r, sigma = simulate_garch(T_SIM, pset["omega"], pset["alpha"],
                                  pset["beta"], seed)
        out = regress_once(r, sigma, seed)
        if out is None:
            continue
        results.append(out)
    df = pd.DataFrame(results)
    return df


def summarise(df):
    b = df["beta_vix"].to_numpy()
    p = df["p_vix"].to_numpy()
    t = df["t_vix"].to_numpy()
    return {
        "n_sim":       int(len(df)),
        "mean_beta":   float(np.mean(b)),
        "median_beta": float(np.median(b)),
        "sd_beta":     float(np.std(b, ddof=1)),
        "frac_neg":    float((b < 0).mean()),
        "frac_neg1":   float(((b < 0) & (p < 0.01)).mean()),
        "frac_neg5":   float(((b < 0) & (p < 0.05)).mean()),
        "mean_t":      float(np.mean(t)),
        "med_corr":    float(np.median(df["corr_RV_pvix"])),
    }


def main():
    logfile = LOG_DIR / "run_mc_lagged.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(logfile, mode="w"), logging.StreamHandler()],
    )
    log = logging.getLogger("mc_lagged")
    log.info("D6 — persistence MC with lagged/heteroskedastic pseudo-VIX")
    log.info("phi=%.2f, gamma=%.2f, kappa=%.2f, T=%d, N_sim=%d",
             PHI, GAMMA, KAPPA, T_SIM, N_SIM)

    summary_rows = []
    for pset in GRID:
        persistence = pset["alpha"] + pset["beta"]
        log.info("=== %s (alpha=%.3f, beta=%.3f, a+b=%.3f) ===",
                 pset["tag"], pset["alpha"], pset["beta"], persistence)
        df = run_cell(pset, N_SIM, seed0=1000 * (1 + GRID.index(pset)))
        s = summarise(df)
        s.update({"tag": pset["tag"],
                  "persistence": persistence,
                  "alpha": pset["alpha"], "beta": pset["beta"]})
        log.info(
            "  n=%d, mean_beta=%.5f, median=%.5f, frac<0=%.2f, "
            "frac<0@1%%=%.2f, frac<0@5%%=%.2f, med corr(RV,pvix)=%.2f",
            s["n_sim"], s["mean_beta"], s["median_beta"],
            s["frac_neg"], s["frac_neg1"], s["frac_neg5"],
            s["med_corr"],
        )
        summary_rows.append(s)
        # Save per-cell replicate dataframe
        df.to_csv(TABLE_DIR / f"mc_lagged_reps_{pset['tag']}.csv", index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLE_DIR / "mc_lagged_summary.csv", index=False)
    log.info("Wrote %s", TABLE_DIR / "mc_lagged_summary.csv")

    # LaTeX table
    tex = [
        r"% D6 lagged/heteroskedastic pseudo-VIX MC",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Persistence Monte Carlo with a \emph{backward-looking}"
        r" pseudo-VIX construction (D6). Pseudo-VIX follows AR(1)"
        r" in log form loading on lagged $\log\hat\sigma_{t-1}^2$"
        r" with a heteroskedastic Gaussian innovation. GARCH(1,1) DGP,"
        r" $T=" + f"{T_SIM}" + r"$ per replication,"
        r" $N_{\mathrm{sim}}=" + f"{N_SIM}" + r"$ per cell.}",
        r"\label{tab:mc_pseudo_vix_lagged}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"$\alpha+\beta$ & $n$ & mean $\hat\beta_{\mathrm{vix}}$ &"
        r" median & Frac.\ neg. &"
        r" Frac.\ $<0$ @1\% & Frac.\ $<0$ @5\% & med corr($\hat\sigma$,pvix)"
        r" \\",
        r"\midrule",
    ]
    for row in summary_rows:
        tex.append(
            f"{row['persistence']:.3f} & {row['n_sim']} & "
            f"{row['mean_beta']:+.5f} & "
            f"{row['median_beta']:+.5f} & "
            f"{row['frac_neg']:.2f} & "
            f"{row['frac_neg1']:.2f} & "
            f"{row['frac_neg5']:.2f} & "
            f"{row['med_corr']:.2f} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLE_DIR / "table_mc_pseudo_vix_lagged.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8")
    log.info("Wrote %s", TABLE_DIR / "table_mc_pseudo_vix_lagged.tex")

    print()
    print("== D6 lagged/heteroskedastic pseudo-VIX MC ==")
    print(f"{'persist':>8} {'n':>4} {'mean_beta':>10} {'frac<0':>7} "
          f"{'frac<0@1%':>10} {'frac<0@5%':>10} {'corr':>6}")
    for row in summary_rows:
        print(f"{row['persistence']:>8.3f} {row['n_sim']:>4} "
              f"{row['mean_beta']:>+10.5f} {row['frac_neg']:>7.2f} "
              f"{row['frac_neg1']:>10.2f} {row['frac_neg5']:>10.2f} "
              f"{row['med_corr']:>6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
