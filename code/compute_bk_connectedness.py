"""
compute_bk_connectedness.py -- Sprint 6 M3(3)
==============================================
Referee-response replication addressing Referee B concern M3(3):
"the FTEI-VIX contemporaneous correlation may reflect volatility-on-
volatility feedback rather than a genuinely new frequency-domain
channel; a proper frequency-domain identification requires
frequency-decomposed spillover analysis".

Response: implement the \citet{BarunikKrehlik2018} frequency-domain
generalized-forecast-error variance-decomposition (GFEVD) framework
on bivariate VAR(p) systems in (FTEI_t, VIX_t) for each US equity
index, and report directional spillover FTEI -> VIX and VIX -> FTEI
in three standard frequency bands: short-term (1--5 trading days),
medium-term (5--22 trading days), and long-term (>22 days).

Baruník--Krehlik decomposition (2018, JFEc):
  Given VAR(p): y_t = sum_{k=1}^{p} A_k y_{t-k} + eps_t, cov(eps)=Sigma
  MA(inf) rep:  y_t = sum_{h=0}^{inf} Psi_h eps_{t-h}
  Transfer:     Psi(e^{-i omega}) = (I - sum_k A_k e^{-i k omega})^{-1}
  Spectral density: S(omega) = Psi(e^{-i omega}) Sigma Psi(e^{-i omega})^*
  Frequency-h GFEVD (Baruník-Krehlik 2018 Eq. 12):
    theta_{ij}(omega) = sigma_{jj}^{-1} |(Psi(e^{-i omega}) Sigma)_{ij}|^2
                       / (Psi(e^{-i omega}) Sigma Psi(e^{-i omega})^*)_{ii}
  Band aggregation (over band [omega_1, omega_2]):
    theta_{ij}^{H1:H2} = int_{omega_1}^{omega_2} Gamma(omega) theta_{ij}(omega) d omega
    where Gamma(omega) is the between-frequency density
  Row-normalization for interpretation:
    tilde-theta_{ij}^{H} = theta_{ij}^{H} / sum_k theta_{ik}^{H}

Reproducibility invariants
--------------------------
  * Canonical FTEI-R2 (input = r_t^2)
  * 252-day rolling window, step-size 5 trading days
  * VAR order p = 5 (AIC-suggested for daily-frequency panels)
  * 3 US indices: S&P 500, NASDAQ, Dow Jones
  * Frequency bands (in periods per year, then in trading days):
      Short:  1--5   trading days   (omega in [2*pi/5, pi])
      Med:    5--22  trading days   (omega in [2*pi/22, 2*pi/5])
      Long:   >22    trading days   (omega in [pi/1000, 2*pi/22])

Output
------
  results_v2/bk_connectedness/tables/table_bk_connectedness.tex
  results_v2/bk_connectedness/tables/spillover_bk.csv
  results_v2/bk_connectedness/summary.json
  results_v2/bk_connectedness/run.log

License: Open Financial Data License v1.0 -- Academic Non-Commercial Use
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import fft
from statsmodels.tsa.api import VAR

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA_DIR = (HERE.parent / "data" / "raw").resolve()
OUT_ROOT = (HERE.parent / "results_v2" / "bk_connectedness").resolve()
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
LOG = OUT_ROOT / "run.log"

ROLLING_WINDOW = 252
STEP_SIZE = 5
SAMPLE_START = "2000-01-01"
SAMPLE_END = "2024-12-31"

VAR_ORDER = 5
N_OMEGA = 400  # Fourier grid resolution for band integration

# Three canonical frequency bands (in trading-day periods)
BANDS = {
    "Short (1--5d)":  (2 * np.pi / 5.0,   np.pi),
    "Medium (5--22d)": (2 * np.pi / 22.0, 2 * np.pi / 5.0),
    "Long (>22d)":     (np.pi / 1000.0,   2 * np.pi / 22.0),
}

US_INDICES = {
    "S&P 500":          "GSPC.csv",
    "NASDAQ Composite": "IXIC.csv",
    "Dow Jones":        "DJI.csv",
}


def log(msg):
    line = f"[{datetime.utcnow().isoformat(timespec='seconds')}Z] {msg}"
    print(line)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_returns(csv_name):
    df = pd.read_csv(DATA_DIR / csv_name, skiprows=[1, 2])
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    close = close.loc[SAMPLE_START:SAMPLE_END]
    return np.log(close / close.shift(1)).dropna()


def load_vix():
    df = pd.read_csv(DATA_DIR / "VIXCLS.csv")
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    vix = pd.to_numeric(df["VIXCLS"], errors="coerce")
    return vix.loc[SAMPLE_START:SAMPLE_END].ffill().dropna()


def _spectral_ftei(x):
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
    p = p[p > 0]
    return float(np.clip(-np.sum(p * np.log(p)) / (np.log(n // 2) + 1e-12),
                         0.0, 1.0))


def ftei_R2(r):
    return _spectral_ftei(r * r)


def build_bivariate_series(name, csv, vix):
    """(FTEI_t, VIX_t) at rolling mid-dates, aligned."""
    r_ser = load_returns(csv)
    r = r_ser.values
    dates = r_ser.index
    rows = []
    for s in range(0, len(r) - ROLLING_WINDOW + 1, STEP_SIZE):
        mid = s + ROLLING_WINDOW // 2
        rows.append({
            "mid_date": dates[mid],
            "FTEI":     ftei_R2(r[s:s + ROLLING_WINDOW]),
            "VIX":      vix.asof(dates[mid]),
        })
    df = pd.DataFrame(rows).dropna(subset=["FTEI", "VIX"]).set_index("mid_date")
    return df


# ---------------------------------------------------------------------------
# Baruník--Krehlik frequency-domain GFEVD (bivariate case k=2)
# ---------------------------------------------------------------------------
def transfer_function(A_list, omega):
    """Compute Psi(e^{-i omega}) = (I - sum_k A_k e^{-i k omega})^{-1}
    for a VAR(p) with coefficient matrices A_1,...,A_p.
    Returns (k, k) complex-valued matrix.
    """
    k = A_list[0].shape[0]
    M = np.eye(k, dtype=complex)
    for lag_idx, Ak in enumerate(A_list, start=1):
        M -= Ak * np.exp(-1j * lag_idx * omega)
    return np.linalg.inv(M)


def bk_gfevd_band(A_list, Sigma, band):
    """
    Frequency-band-aggregated generalized FEVD (Baruník--Krehlik 2018).

    Returns a (k, k) matrix Theta_H with
      Theta_H[i, j] = spillover FROM j TO i within the frequency band H.

    Row-normalization is applied so each row sums to 1 (across all bands
    combined). We return the un-normalized band matrix; the caller
    normalizes across bands and rows.
    """
    k = A_list[0].shape[0]
    om_lo, om_hi = band
    omegas = np.linspace(om_lo, om_hi, N_OMEGA)
    domega = omegas[1] - omegas[0]

    Sigma = np.asarray(Sigma, dtype=complex)
    Theta = np.zeros((k, k), dtype=float)
    # Also accumulate the diagonal of S(omega) for normalization
    S_diag_total = np.zeros(k, dtype=float)

    for om in omegas:
        Psi = transfer_function(A_list, om)
        PS = Psi @ Sigma            # (k, k) complex
        S = PS @ Psi.conj().T       # (k, k) hermitian
        S_diag = np.real(np.diag(S))
        # theta_ij(omega) = |PS[i,j]|^2 / (sigma_{jj} * S_diag[i])
        for i in range(k):
            for j in range(k):
                num = np.abs(PS[i, j]) ** 2
                den = np.real(Sigma[j, j]) * S_diag[i]
                if den > 1e-14:
                    Theta[i, j] += (num / den) * domega
        S_diag_total += S_diag * domega

    return Theta, S_diag_total


def bk_spillover_table(y, p=VAR_ORDER):
    """
    Fit VAR(p), decompose into three bands, and compute directional
    connectedness measures a la Baruník--Krehlik (2018).

    Parameters
    ----------
    y : (T, k) DataFrame with columns [FTEI, VIX] (in that order)
    p : VAR order

    Returns
    -------
    dict with per-band matrices and net spillover indices.
    """
    model = VAR(y)
    res = model.fit(p)
    A_list = [res.coefs[i] for i in range(p)]
    Sigma = res.sigma_u.values

    # Compute per-band un-normalized Theta and total (over all freq)
    band_thetas = {}
    total_theta = np.zeros_like(Sigma)
    for label, band in BANDS.items():
        Th, _ = bk_gfevd_band(A_list, Sigma, band)
        band_thetas[label] = Th
        total_theta += Th

    # Row-normalize each band matrix by TOTAL row sum (across bands)
    # so band shares sum to 1 across bands+destinations
    row_sums_total = total_theta.sum(axis=1, keepdims=True)
    normalized = {}
    for label, Th in band_thetas.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            Nrm = np.where(row_sums_total > 0, Th / row_sums_total, 0.0)
        normalized[label] = Nrm

    # Interpret: variable indices
    # y.columns = ["FTEI", "VIX"]; index 0 = FTEI, index 1 = VIX
    #   Th[i,j] = spillover FROM j TO i, so:
    #   Th[0,1] = FROM VIX TO FTEI
    #   Th[1,0] = FROM FTEI TO VIX
    result = {"var_order": p}
    for label, Nrm in normalized.items():
        result[label] = {
            "FROM_VIX_TO_FTEI": float(Nrm[0, 1]),
            "FROM_FTEI_TO_VIX": float(Nrm[1, 0]),
            "NET_FTEI_TO_VIX":  float(Nrm[1, 0] - Nrm[0, 1]),
        }
    return result


def _fmt_pct(x):
    return f"{100.0 * x:.2f}"


def main():
    if LOG.exists():
        LOG.unlink()
    log("=" * 68)
    log("Sprint 6 M3(3): Baruník--Krehlik (2018) frequency-domain")
    log("bivariate spillover: (FTEI, VIX) VAR({}) decomposition".format(VAR_ORDER))
    log("=" * 68)

    vix = load_vix()
    log(f"VIX loaded: {len(vix)} obs")

    all_results = {}
    for name, csv in US_INDICES.items():
        log(f"\n>>> {name}")
        df = build_bivariate_series(name, csv, vix)
        log(f"    T = {len(df)} bivariate observations")

        # Standardize each series (Baruník-Krehlík convention)
        y = df.copy()
        y["FTEI"] = (y["FTEI"] - y["FTEI"].mean()) / y["FTEI"].std()
        y["VIX"]  = (y["VIX"]  - y["VIX"].mean())  / y["VIX"].std()
        y = y[["FTEI", "VIX"]].dropna()

        R = bk_spillover_table(y, p=VAR_ORDER)
        all_results[name] = R
        for band_label in BANDS.keys():
            r = R[band_label]
            log(f"    [{band_label:16s}] "
                f"VIX->FTEI = {100*r['FROM_VIX_TO_FTEI']:6.2f}%  "
                f"FTEI->VIX = {100*r['FROM_FTEI_TO_VIX']:6.2f}%  "
                f"NET(F->V) = {100*r['NET_FTEI_TO_VIX']:+6.2f}%")

    # -----------------------------------------------------------------------
    # LaTeX table
    # -----------------------------------------------------------------------
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\caption{Frequency-domain spillover between "
                 r"$\FTEIRb_t$ and $\text{VIX}_t$ using the "
                 r"\citet{BarunikKrehlik2018} bivariate GFEVD "
                 r"decomposition of a VAR("
                 f"{VAR_ORDER}"
                 r") system. Each cell reports the row-normalized share of "
                 r"forecast-error variance in the destination variable "
                 r"originating from the source variable within the given "
                 r"frequency band, integrating "
                 f"$N={N_OMEGA}$"
                 r" Fourier evaluations per band. Short-, medium-, and "
                 r"long-term bands correspond to 1--5, 5--22, and $>22$ "
                 r"trading-day periods respectively.}")
    lines.append(r"\label{tab:bk_connectedness}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{ll" + "c" * len(BANDS) + "c}")
    lines.append(r"\toprule")
    hdr = " & ".join([f"{lbl}" for lbl in BANDS.keys()])
    lines.append(r"Index & Direction & " + hdr + r" & All bands \\")
    lines.append(r"\midrule")
    for name, R in all_results.items():
        # ROW 1: FROM VIX TO FTEI (%)
        v_row = [name, r"VIX $\to$ FTEI"]
        total_vf = 0.0
        for band_label in BANDS.keys():
            x = R[band_label]["FROM_VIX_TO_FTEI"]
            total_vf += x
            v_row.append(_fmt_pct(x))
        v_row.append(_fmt_pct(total_vf))
        lines.append(" & ".join(v_row) + r" \\")
        # ROW 2: FROM FTEI TO VIX (%)
        f_row = ["", r"FTEI $\to$ VIX"]
        total_fv = 0.0
        for band_label in BANDS.keys():
            x = R[band_label]["FROM_FTEI_TO_VIX"]
            total_fv += x
            f_row.append(_fmt_pct(x))
        f_row.append(_fmt_pct(total_fv))
        lines.append(" & ".join(f_row) + r" \\")
        # ROW 3: NET (FTEI -> VIX)
        n_row = ["", r"NET (F $\to$ V)"]
        total_net = 0.0
        for band_label in BANDS.keys():
            x = R[band_label]["NET_FTEI_TO_VIX"]
            total_net += x
            n_row.append(f"{100.0 * x:+.2f}")
        n_row.append(f"{100.0 * total_net:+.2f}")
        lines.append(" & ".join(n_row) + r" \\")
        lines.append(r"\addlinespace[2pt]")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    lines.append(r"\item \textit{Notes.} Bivariate VAR("
                 f"{VAR_ORDER}"
                 r") on the standardized pair $(\FTEIRb_t, \text{VIX}_t)$, "
                 r"$252$-day FTEI rolling window with step-size $5$ trading "
                 r"days. Directional spillover $j \to i$ is the row-"
                 r"normalized share of $i$'s forecast-error variance "
                 r"attributable to shocks in $j$ within the frequency band. "
                 r"NET is the difference "
                 r"$\text{FTEI}\!\to\!\text{VIX}$ minus "
                 r"$\text{VIX}\!\to\!\text{FTEI}$; positive values indicate "
                 r"that FTEI is a net transmitter to VIX in the given "
                 r"frequency band. Values in percent.")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    (OUT_ROOT / "tables" / "table_bk_connectedness.tex").write_text(
        "\n".join(lines), encoding="utf-8")
    log(f"\n[OK] Table -> {OUT_ROOT / 'tables/table_bk_connectedness.tex'}")

    # CSV
    csv_rows = []
    for name, R in all_results.items():
        for band_label in BANDS.keys():
            r = R[band_label]
            csv_rows.append({
                "index":            name,
                "band":             band_label,
                "VIX_to_FTEI":      r["FROM_VIX_TO_FTEI"],
                "FTEI_to_VIX":      r["FROM_FTEI_TO_VIX"],
                "NET_FTEI_to_VIX":  r["NET_FTEI_TO_VIX"],
            })
    pd.DataFrame(csv_rows).to_csv(OUT_ROOT / "tables" / "spillover_bk.csv",
                                  index=False, encoding="utf-8")

    (OUT_ROOT / "summary.json").write_text(json.dumps({
        "utc_completed":       datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "spec":                "canonical FTEI-R2, Barunik-Krehlik 2018 GFEVD",
        "response_to_referee": "M3(3) frequency-domain identification of FTEI-VIX channel",
        "var_order":           VAR_ORDER,
        "omega_grid":          N_OMEGA,
        "bands":               {k: [float(v[0]), float(v[1])] for k, v in BANDS.items()},
        "results":             all_results,
    }, indent=2, default=str), encoding="utf-8")

    log(f"[OK] Summary -> {OUT_ROOT / 'summary.json'}")
    log("Done.")


if __name__ == "__main__":
    main()
