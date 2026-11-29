from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

RESULTS_DIR = Path("./results_selected_methods")

INPUT_FILE = (
    RESULTS_DIR / "daily_selected_method_reduction_vs_uncontrolled.csv"
)

OUTPUT_PNG = RESULTS_DIR / "figure_peak_demand_combined.png"
OUTPUT_PDF = RESULTS_DIR / "figure_peak_demand_combined.pdf"


# ============================================================
# Load existing results
# ============================================================

df = pd.read_csv(INPUT_FILE).sort_values("day")

print(f"Using: {INPUT_FILE}")
print(f"Number of test days: {len(df)}")


# ============================================================
# Publication labels and consistent colors
# ============================================================

COLORS = {
    "Uncontrolled": "tab:blue",
    "Lowest-price": "tab:orange",
    "DRL-Based Smart Charging": "tab:green",
    "Perfect-Foresight": "tab:red",
}


# ============================================================
# Create figure
# ============================================================

# Wide and flat for a two-column paper figure.
fig, (ax1, ax2) = plt.subplots(
    2,
    1,
    figsize=(9.0, 5.2),
    sharex=True,
    gridspec_kw={
        "height_ratios": [1, 1],
        "hspace": 0.18,
    },
)


# ============================================================
# (a) Daily peak demand
# ============================================================

ax1.plot(
    df["day"],
    df["uncontrolled_peak_mw"],
    label="Uncontrolled",
    color=COLORS["Uncontrolled"],
    linewidth=1.0,
)

ax1.plot(
    df["day"],
    df["lowest_price_peak_mw"],
    label="Lowest-price",
    color=COLORS["Lowest-price"],
    linewidth=1.0,
)

ax1.plot(
    df["day"],
    df["dreamerv3_peak_mw"],
    label="DRL-Based Smart Charging",
    color=COLORS["DRL-Based Smart Charging"],
    linewidth=1.0,
)

ax1.plot(
    df["day"],
    df["perfect_foresight_peak_mw"],
    label="Perfect-Foresight",
    color=COLORS["Perfect-Foresight"],
    linewidth=1.0,
)

ax1.set_ylabel("Peak grid import (MW)", fontsize=8.5)

ax1.set_title(
    "(a) Daily peak demand",
    fontsize=10,
    pad=4,
)

ax1.legend(
    loc="upper left",
    fontsize=8.5,
    frameon=True,
    ncol=2,
)

ax1.grid(
    True,
    alpha=0.20,
    linewidth=0.5,
)


# ============================================================
# (b) Daily peak-demand reduction
# ============================================================

ax2.plot(
    df["day"],
    df["lowest_price_peak_reduction_percent"],
    label="Lowest-price",
    color=COLORS["Lowest-price"],
    linewidth=1.0,
)

ax2.plot(
    df["day"],
    df["dreamerv3_peak_reduction_percent"],
    label="DRL-Based Smart Charging",
    color=COLORS["DRL-Based Smart Charging"],
    linewidth=1.0,
)

ax2.plot(
    df["day"],
    df["perfect_foresight_peak_reduction_percent"],
    label="Perfect-Foresight",
    color=COLORS["Perfect-Foresight"],
    linewidth=1.0,
)

# Zero corresponds to the uncontrolled baseline.
ax2.axhline(
    0,
    color=COLORS["Uncontrolled"],
    linestyle="--",
    linewidth=0.9,
)

ax2.set_title(
    "(b) Daily peak-demand reduction relative to uncontrolled charging",
    fontsize=10,
    pad=4,
)

ax2.set_xlabel("Test day", fontsize=8.5)
ax2.set_ylabel("Peak reduction (%)", fontsize=8.5)

ax2.legend(
    loc="lower center",
    fontsize=9.5,
    frameon=True,
    ncol=3,
)

ax2.grid(
    True,
    alpha=0.20,
    linewidth=0.5,
)


# ============================================================
# Formatting
# ============================================================

for ax in (ax1, ax2):

    ax.tick_params(
        axis="both",
        labelsize=8,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.7)


# Keep both panels aligned.
fig.align_ylabels([ax1, ax2])

fig.subplots_adjust(
    left=0.09,
    right=0.99,
    top=0.97,
    bottom=0.10,
)


# ============================================================
# Save
# ============================================================

fig.savefig(
    OUTPUT_PNG,
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT_PDF,
    bbox_inches="tight",
)

plt.show()

print(f"Saved PNG: {OUTPUT_PNG}")
print(f"Saved PDF: {OUTPUT_PDF}")