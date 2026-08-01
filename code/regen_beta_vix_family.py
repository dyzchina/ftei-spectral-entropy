"""
regen_beta_vix_family.py
========================
Sprint 3 / Day 3 — Regenerate Figure 4 (beta_vix_family.png) with the
v1.6 spec ordering: FTEI-R2 (canonical) / FTEI-M (robustness) / FTEI-R1
(robustness). Consumes only the existing regression_family.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IN_CSV = ROOT / "results_v2" / "main" / "tables" / "regression_family.csv"
OUT_FIG = ROOT / "results_v2" / "main" / "figures" / "beta_vix_family.png"

# v1.6 spec order — canonical first
SPEC_ORDER = ["FTEI-R2", "FTEI-M", "FTEI-R1"]
INDEX_ORDER = ["S&P 500", "NASDAQ Composite", "Dow Jones"]

# Colour palette: canonical (R2) darker/prominent; robustness (M, R1) muted
palette = {
    "FTEI-R2": "#B8570F",  # darkorange (canonical, prominent)
    "FTEI-M":  "#1F4E79",  # navy (robustness)
    "FTEI-R1": "#2E7D32",  # darkgreen (robustness)
}
label_role = {
    "FTEI-R2": "canonical",
    "FTEI-M":  "robustness",
    "FTEI-R1": "robustness",
}


def main():
    df = pd.read_csv(IN_CSV)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x_labels, betas, ses, colors = [], [], [], []
    for spec in SPEC_ORDER:
        for idx in INDEX_ORDER:
            row = df[(df["spec"] == spec) & (df["index"] == idx)].iloc[0]
            x_labels.append(f"{spec}\n{idx.split()[0]}")
            betas.append(float(row["beta_vix"]))
            ses.append(float(row["se_vix"]))
            colors.append(palette[spec])

    positions = np.arange(len(x_labels))
    betas = np.array(betas)
    ses = np.array(ses)

    bars = ax.bar(
        positions, betas,
        yerr=1.96 * ses,
        capsize=4,
        color=colors,
        alpha=0.88,
        edgecolor="black",
        linewidth=0.6,
    )

    # Highlight the canonical FTEI-R2 block with a subtle underline
    for i, spec in enumerate([s for s in SPEC_ORDER for _ in INDEX_ORDER]):
        if spec == "FTEI-R2":
            bars[i].set_edgecolor("#5C2C05")
            bars[i].set_linewidth(1.4)

    ax.axhline(0, color="black", linewidth=0.7)

    # Block separators between spec groups
    for k in range(1, len(SPEC_ORDER)):
        ax.axvline(k * len(INDEX_ORDER) - 0.5, color="grey",
                   linewidth=0.6, linestyle="--", alpha=0.5)

    # Spec group labels along the top
    ax_top = ax.secondary_xaxis("top")
    group_positions = [
        (i * len(INDEX_ORDER) + (len(INDEX_ORDER) - 1) / 2)
        for i in range(len(SPEC_ORDER))
    ]
    group_labels = [
        f"{spec}\n({label_role[spec]})" for spec in SPEC_ORDER
    ]
    ax_top.set_xticks(group_positions)
    ax_top.set_xticklabels(group_labels, fontsize=9, fontweight="bold")
    ax_top.tick_params(axis="x", length=0)

    ax.set_xticks(positions)
    ax.set_xticklabels(x_labels, rotation=0, fontsize=8)
    ax.set_ylabel(r"$\beta_{\mathrm{VIX}}$", fontsize=11)
    ax.set_title(
        r"FTEI-family: $\hat\beta_{\mathrm{VIX}}$ with 95% HAC CI "
        r"(canonical block first, robustness blocks right)",
        fontsize=10.5, fontweight="bold",
    )
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[Wrote] {OUT_FIG}")
    print(f"        (v1.6 order: R2 canonical → M → R1)")


if __name__ == "__main__":
    main()
