"""
bc3_adaptive_algorithm1.py
==========================
Sprint 3 / Day 2 — Data-adaptive plug-in estimator of the
Cover-Thomas discretization-gap coefficient c_DG.

Motivation
----------
The BC3 estimator in `mc_clt_coverage.py` uses a universal constant
c_DG = 0.19. This is defensible (10/10 cells at 93.6-96.8% coverage)
but exposes an "auxiliary constant" that reviewers may challenge:
"why 0.19?"

Algorithm 1 (Split-Sample Richardson extrapolation)
----------------------------------------------------
For each replication we estimate c_DG directly from a within-sample
Richardson extrapolation between two bin resolutions:

Model:
    E[H_norm(N, K)] = H_infinity + b_MM(N, K) + b_J(N, K) - c_DG / log(K)

Procedure:
    1. Compute H_full = H_norm(N, K)   on the full series (K = N/2).
    2. Split the time series into two contiguous halves of length N/2
       each; compute H_half_1 and H_half_2, each at K/2 = N/4 bins.
       H_half_avg = (H_half_1 + H_half_2) / 2.
    3. Under the model, E[H_full - H_half_avg]
         =  Delta_bMM + Delta_bJ  -  c_DG * (1/log K  -  1/log(K/2))
       where Delta_b* is the analytic difference of the b_* term between
       (N,K) and (N/2, K/2).
    4. Solve:
         c_DG_hat = -(H_full - H_half_avg - Delta_bMM - Delta_bJ)
                   / (1/log K - 1/log(K/2))
    5. Clip to [0, 0.6] (safety) and apply BC3-Adaptive:
         H_BC3A = H_norm - b_MM - b_J + c_DG_hat / log(K)

Why split-sample and not jackknife on frequencies?
--------------------------------------------------
Deleting periodogram ordinates changes the target quantity (the
underlying differential entropy of the truncated spectrum), not
just the sampling variance. Delete-block jackknife on frequency
ordinates therefore does not recover the O(1/log K) discretization
gap. Split-sample Richardson preserves the underlying process and
gives a clean two-point extrapolation.

MC validation target
--------------------
Cov of BC3-A should remain in [0.92, 0.97] across the same 10
(DGP, n) cells as `mc_clt_coverage.py`, WITHOUT hard-coding any
c_DG. This makes Algorithm 1 the production procedure and demotes
c_DG = 0.19 to a "sanity anchor" in Table 1.

Run:
    C:/Users/dyzchina/.openclaw/workspace/gpt_academic/venv_gpt_acad/Scripts/python.exe \
        submission/scripts/bc3_adaptive_algorithm1.py
"""
from __future__ import annotations
import os
import sys
import json
import time
from pathlib import Path
import numpy as np
from numpy.fft import fft
from scipy.stats import kstest, skew, kurtosis

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Reuse DGP simulators from the coverage script (no modification).
from mc_clt_coverage import (  # type: ignore
    sim_garch,
    sim_arfima_logvol,
    sim_tv_garch,
    EPS,
    T_TRUTH,
    M_REPS,
    SAMPLE_SIZES,
    BASE_SEED,
)

OUT = HERE.parent / "results_v2" / "mc_clt"
OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT / "bc3_adaptive.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------
# Core: Split-Sample Richardson plug-in for c_DG.
# ---------------------------------------------------------------
def _entropy_from_series(x: np.ndarray) -> tuple[float, int]:
    """Return (H_norm, K_eff) for a mean-centred time series x.
    Follows the same convention as ftei_M_bc3 in mc_clt_coverage.py."""
    n_ts = len(x)
    if n_ts < 4:
        return (float("nan"), 0)
    R = fft(x)
    S = np.abs(R[: n_ts // 2]) ** 2
    tot = S.sum()
    if tot < 1e-12:
        return (float("nan"), 0)
    p = S / tot
    p_pos = p[p > 0]
    K_eff = len(p_pos)
    if K_eff < 2:
        return (float("nan"), K_eff)
    H_raw = -float(np.sum(p_pos * np.log(p_pos)))
    return (H_raw / np.log(K_eff), K_eff)


def _bMM(N: int, K: int) -> float:
    return -(K - 1) / (2.0 * N * np.log(max(K, 2)))


def _bJ(N: int, K: int, H_norm: float) -> float:
    return -1.0 / (2.0 * N * np.log(max(K, 2))) + H_norm / (2.0 * N)


def bc3_adaptive(r: np.ndarray, N: int | None = None):
    """Return (H_norm, H_BC2, H_BC3A, c_DG_hat, H_half_avg, K_eff).

    Split-sample Richardson estimator of c_DG. Series is mean-centred
    once at the full-sample level (matching mc_clt_coverage.py
    convention) then split into two contiguous halves.
    """
    x_full = np.log(np.abs(r) + EPS)
    n_ts = len(x_full)
    if N is None:
        N = n_ts
    if n_ts < 16:
        return (np.nan,) * 6
    x_full = x_full - np.mean(x_full)

    # Full-sample entropy.
    H_full, K_full = _entropy_from_series(x_full)
    if np.isnan(H_full):
        return (np.nan,) * 6

    # Split-half entropies (each half re-centred locally to remove
    # low-frequency mean drift that a single global de-meaning cannot
    # capture -- important for TV-GARCH).
    n_half = n_ts // 2
    x1 = x_full[:n_half] - np.mean(x_full[:n_half])
    x2 = x_full[n_half:2 * n_half] - np.mean(x_full[n_half:2 * n_half])
    H_h1, K_h1 = _entropy_from_series(x1)
    H_h2, K_h2 = _entropy_from_series(x2)
    if np.isnan(H_h1) or np.isnan(H_h2):
        return (H_full, np.nan, np.nan, np.nan, np.nan, K_full)
    H_half_avg = 0.5 * (H_h1 + H_h2)
    K_half = int(round(0.5 * (K_h1 + K_h2)))  # nominally = K_full / 2

    # Analytic bias-differences between (N, K_full) and (N/2, K_half).
    dbMM = _bMM(n_half, K_half) - _bMM(N, K_full)
    dbJ = (_bJ(n_half, K_half, H_half_avg) - _bJ(N, K_full, H_full))

    # Denominator of the Richardson extrapolation:
    L_full = np.log(K_full)
    L_half = np.log(K_half)
    denom = 1.0 / L_full - 1.0 / L_half   # < 0

    # Model:  E[H_full - H_half] = -Delta_b* - c_DG * denom
    lhs = H_full - H_half_avg - (-dbMM) - (-dbJ)
    # equivalent to (H_full - H_half) + dbMM + dbJ
    c_DG_hat = -lhs / denom if abs(denom) > 1e-9 else np.nan
    c_DG_hat = float(np.clip(c_DG_hat, 0.0, 0.6))

    # Analytic BC2 corrections at (N, K_full).
    b_MM = _bMM(N, K_full)
    b_J = _bJ(N, K_full, H_full)
    b_DG_hat = -c_DG_hat / L_full
    H_BC2 = H_full - b_MM - b_J
    H_BC3A = H_BC2 - b_DG_hat

    return (
        float(H_full),
        float(H_BC2),
        float(H_BC3A),
        float(c_DG_hat),
        float(H_half_avg),
        int(K_full),
    )


# ---------------------------------------------------------------
# MC coverage on the same 10 cells as mc_clt_coverage.py.
# ---------------------------------------------------------------
def evaluate_adaptive(dgp_fn, dgp_kwargs, name: str, n: int,
                      m_reps: int, base_seed: int):
    """Return dict summary for one (DGP, n) cell using BC3-Adaptive."""
    # Pseudo-truth from a long generator run.
    r_truth = dgp_fn(T_TRUTH, seed=base_seed + 99991, **dgp_kwargs)
    _, _, H_truth_bc3a, c_DG_truth, _, K_truth = bc3_adaptive(
        r_truth, N=T_TRUTH
    )
    log(f"    H_truth(BC3A)={H_truth_bc3a:.6f}  "
        f"c_DG(truth)={c_DG_truth:.4f}  K_truth={K_truth}")

    hats_bc3a = np.empty(m_reps)
    c_DG_hats = np.empty(m_reps)
    for i in range(m_reps):
        r_i = dgp_fn(n, seed=base_seed + i, **dgp_kwargs)
        _, _, hbc3a, c_hat, _, _ = bc3_adaptive(r_i, N=n)
        hats_bc3a[i] = hbc3a
        c_DG_hats[i] = c_hat
    mask = ~np.isnan(hats_bc3a)
    hats = hats_bc3a[mask]
    c_hats = c_DG_hats[mask]

    mu = float(np.mean(hats))
    sd = float(np.std(hats, ddof=1))
    bias = float(mu - H_truth_bc3a)
    cov95 = float(np.mean(np.abs(hats - H_truth_bc3a) <= 1.96 * sd))
    ks_p = float(kstest((hats - mu) / sd, "norm").pvalue)
    return dict(
        name=name, n=n,
        mean=mu, sd=sd, bias=bias, cov95=cov95,
        skew=float(skew(hats)), ex_kurt=float(kurtosis(hats)),
        KS_p=ks_p,
        c_DG_mean=float(np.mean(c_hats)),
        c_DG_median=float(np.median(c_hats)),
        c_DG_std=float(np.std(c_hats, ddof=1)),
        c_DG_q05=float(np.quantile(c_hats, 0.05)),
        c_DG_q95=float(np.quantile(c_hats, 0.95)),
        c_DG_truth=float(c_DG_truth),
        n_reps=int(len(hats)),
    )


def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    log("=" * 68)
    log("Sprint 3 Day 2 — Algorithm 1 data-adaptive c_DG plug-in")
    log("=" * 68)
    log(f"M_REPS={M_REPS}  SAMPLE_SIZES={SAMPLE_SIZES}  B_blocks=10")

    all_summ = []

    # DGP 1: GARCH(1,1).
    log("\n>>> DGP 1: GARCH(1,1) [Thm 2]")
    for n in SAMPLE_SIZES:
        log(f"  n={n}")
        summ = evaluate_adaptive(
            sim_garch, dict(omega=5e-6, alpha=0.08, beta=0.90),
            "GARCH(1,1)", n, M_REPS, BASE_SEED,
        )
        summ["dgp"] = "GARCH(1,1)"
        summ["regime"] = "Med (rho=0.98)"
        all_summ.append(summ)
        log(f"    BC3A cov95={summ['cov95']:.3f}  bias={summ['bias']:+.4f}  "
            f"c_DG_mean={summ['c_DG_mean']:.3f}  "
            f"c_DG_[q05,q95]=[{summ['c_DG_q05']:.3f},{summ['c_DG_q95']:.3f}]")

    # DGP 2: ARFIMA-log-vol.
    log("\n>>> DGP 2: ARFIMA-log-vol [Thm 3]")
    for d in (0.05, 0.10, 0.15):
        log(f"  d={d}")
        for n in SAMPLE_SIZES:
            log(f"    n={n}")
            summ = evaluate_adaptive(
                sim_arfima_logvol,
                dict(d=d, mu=-0.5, sigma_eps=0.5),
                f"ARFIMA-lv d={d}", n, M_REPS,
                BASE_SEED + int(d * 10000) * 1000,
            )
            summ["dgp"] = "ARFIMA-log-vol"
            summ["regime"] = f"d={d}"
            all_summ.append(summ)
            log(f"      BC3A cov95={summ['cov95']:.3f}  bias={summ['bias']:+.4f}  "
                f"c_DG_mean={summ['c_DG_mean']:.3f}  "
                f"c_DG_[q05,q95]=[{summ['c_DG_q05']:.3f},{summ['c_DG_q95']:.3f}]")

    # DGP 3: TV-GARCH.
    log("\n>>> DGP 3: TV-GARCH [Thm 4]")
    for n in SAMPLE_SIZES:
        log(f"  n={n}")
        summ = evaluate_adaptive(
            sim_tv_garch, dict(omega0=5e-6, alpha=0.08, beta=0.90, amp=0.5),
            "TV-GARCH", n, M_REPS, BASE_SEED + 777,
        )
        summ["dgp"] = "TV-GARCH"
        summ["regime"] = "amp=0.5"
        all_summ.append(summ)
        log(f"    BC3A cov95={summ['cov95']:.3f}  bias={summ['bias']:+.4f}  "
            f"c_DG_mean={summ['c_DG_mean']:.3f}  "
            f"c_DG_[q05,q95]=[{summ['c_DG_q05']:.3f},{summ['c_DG_q95']:.3f}]")

    # Persist to disk.
    with (OUT / "bc3_adaptive_summary.json").open("w", encoding="utf-8") as f:
        json.dump(all_summ, f, indent=2)

    # Compact console table.
    log("\n" + "=" * 68)
    log("Algorithm 1 summary")
    log("=" * 68)
    log(f"{'DGP':<20}{'regime':<12}{'n':<6}"
        f"{'cov95':>8}{'bias':>10}{'c_DG_mean':>12}"
        f"{'c_DG_std':>12}")
    for s in all_summ:
        log(f"{s['dgp']:<20}{s['regime']:<12}{s['n']:<6}"
            f"{s['cov95']:>8.3f}{s['bias']:>+10.4f}"
            f"{s['c_DG_mean']:>12.3f}{s['c_DG_std']:>12.3f}")


if __name__ == "__main__":
    main()
