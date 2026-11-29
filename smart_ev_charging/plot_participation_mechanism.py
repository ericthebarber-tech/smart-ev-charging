from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

RESULTS_DIR = Path("./results_smart_participation")

INPUT_FILE = (
    RESULTS_DIR / "participation_step_metrics.csv"
)

OUTPUT_PNG = (
    RESULTS_DIR / "figure_participation_mechanism.png"
)

OUTPUT_PDF = (
    RESULTS_DIR / "figure_participation_mechanism.pdf"
)


# ============================================================
# Column names produced by
# evaluate_smart_charging_participation_current.py
# ============================================================

PARTICIPATION_COL = "actual_participation"
DAY_COL = "day"
STEP_COL = "step"

EV_POWER_COL = "ev_p_mw"
GRID_POWER_COL = "grid_p_mw"


# ============================================================
# Load data
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Could not find:\n{INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print(f"Using: {INPUT_FILE}")
print(f"Rows: {len(df):,}")
print("Columns:")
print(df.columns.tolist())


# ============================================================
# Verify required columns
# ============================================================

required_columns = [
    PARTICIPATION_COL,
    DAY_COL,
    STEP_COL,
    EV_POWER_COL,
    GRID_POWER_COL,
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise KeyError(
        "\nMissing required columns:\n"
        f"{missing_columns}\n\n"
        "Available columns:\n"
        f"{df.columns.tolist()}"
    )


# ============================================================
# Convert required columns to numeric
# ============================================================

for col in required_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )

df = (
    df
    .dropna(subset=required_columns)
    .reset_index(drop=True)
)

if len(df) == 0:
    raise ValueError(
        "No valid rows remain after cleaning the data."
    )


# ============================================================
# Convert actual participation to percentage
#
# In the evaluation CSV, actual_participation is expected
# to be stored as a fraction:
#
#     0.0000 ->   0.0%
#     0.2222 ->  22.2%
#     ...
#     1.0000 -> 100.0%
#
# The code also handles the case where percentages were
# already stored directly.
# ============================================================

if df[PARTICIPATION_COL].max() <= 1.01:

    df["participation_percent"] = (
        100.0 * df[PARTICIPATION_COL]
    )

else:

    df["participation_percent"] = (
        df[PARTICIPATION_COL]
    )


# ============================================================
# Find participation levels
# ============================================================

participation_levels = np.sort(
    df["participation_percent"].unique()
)

print()
print("Participation levels found:")

for p in participation_levels:
    print(f"  {p:.2f}%")


# ============================================================
# Check number of test days
# ============================================================

print()
print("Number of test days by participation:")

for p in participation_levels:

    subset = df[
        np.isclose(
            df["participation_percent"],
            p,
        )
    ]

    n_days = subset[DAY_COL].nunique()

    print(
        f"  {p:6.2f}% : "
        f"{n_days} days"
    )


# ============================================================
# Calculate mean daily profiles
#
# For each participation level and each half-hour step,
# average the EV charging power and grid import over all
# test days.
# ============================================================

profiles = (
    df
    .groupby(
        [
            "participation_percent",
            STEP_COL,
        ],
        as_index=False,
    )
    .agg(
        mean_ev_p_mw=(
            EV_POWER_COL,
            "mean",
        ),
        mean_grid_p_mw=(
            GRID_POWER_COL,
            "mean",
        ),
    )
    .sort_values(
        [
            "participation_percent",
            STEP_COL,
        ]
    )
    .reset_index(drop=True)
)


# ============================================================
# Verify episode structure
# ============================================================

steps = np.sort(
    profiles[STEP_COL].unique()
)

print()
print(
    f"Simulation steps found: "
    f"{steps.min():.0f} to {steps.max():.0f}"
)

print(
    f"Number of unique steps: "
    f"{len(steps)}"
)


# ============================================================
# Colors
#
# Same participation level uses the same color in both panels.
# ============================================================

colors = plt.cm.viridis(
    np.linspace(
        0.08,
        0.92,
        len(participation_levels),
    )
)


# ============================================================
# Create figure
#
# Slightly taller than the previous version so that enough
# space is available for the shared legend and its title.
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(9.0, 3.6),
    sharex=True,
)

ax1, ax2 = axes


# ============================================================
# Plot each participation level
# ============================================================

for color, participation in zip(
    colors,
    participation_levels,
):

    subset = profiles[
        np.isclose(
            profiles["participation_percent"],
            participation,
        )
    ].sort_values(STEP_COL)

    # --------------------------------------------------------
    # Legend label
    # --------------------------------------------------------

    if np.isclose(participation, 0.0):

        label = "0%"

    elif np.isclose(participation, 100.0):

        label = "100%"

    else:

        label = f"{participation:.1f}%"

    # --------------------------------------------------------
    # Panel (a): EV charging profile
    # --------------------------------------------------------

    ax1.plot(
        subset[STEP_COL],
        subset["mean_ev_p_mw"],
        color=color,
        linewidth=1.7,
        label=label,
    )

    # --------------------------------------------------------
    # Panel (b): Grid-import profile
    # --------------------------------------------------------

    ax2.plot(
        subset[STEP_COL],
        subset["mean_grid_p_mw"],
        color=color,
        linewidth=1.7,
        label=label,
    )


# ============================================================
# Axis labels
# ============================================================

ax1.set_xlabel(
    "Time of day",
    fontsize=10,
)

ax1.set_ylabel(
    "(a) EV charging power (MW)",
    fontsize=10,
    labelpad=7,
)


ax2.set_xlabel(
    "Time of day",
    fontsize=10,
)

ax2.set_ylabel(
    "(b) Grid import (MW)",
    fontsize=10,
    labelpad=7,
)


# ============================================================
# Time axis
#
# Episode:
#
#   8:00 AM -> 8:00 AM next day
#
# Time step:
#
#   30 minutes
#
# Therefore:
#
#   step  0 =  8 AM
#   step  8 = 12 PM
#   step 16 =  4 PM
#   step 24 =  8 PM
#   step 32 = 12 AM
#   step 40 =  4 AM
#   step 48 =  8 AM next day
#
# The CSV normally contains steps 0-47. The axis extends
# visually to step 48 to show the ending 8 AM tick.
# ============================================================

tick_steps = [
    0,
    8,
    16,
    24,
    32,
    40,
    48,
]

tick_labels = [
    "8 AM",
    "12 PM",
    "4 PM",
    "8 PM",
    "12 AM",
    "4 AM",
    "8 AM",
]


for ax in axes:

    ax.set_xlim(
        0,
        48,
    )

    ax.set_xticks(
        tick_steps
    )

    ax.set_xticklabels(
        tick_labels,
        fontsize=8.5,
    )


# ============================================================
# Grid and appearance
# ============================================================

for ax in axes:

    ax.grid(
        alpha=0.20,
        linewidth=0.5,
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        axis="y",
        labelsize=9,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


# ============================================================
# Shared legend
#
# IMPORTANT:
# bbox_to_anchor is kept below the very top of the figure so
# the legend title is not clipped.
# ============================================================

handles, labels = (
    ax1.get_legend_handles_labels()
)

fig.legend(
    handles,
    labels,
    title="Smart-charging participation",
    loc="upper center",
    bbox_to_anchor=(0.5, 0.985),
    ncol=len(participation_levels),
    fontsize=8,
    title_fontsize=8.5,
    frameon=False,
    handlelength=2.0,
    columnspacing=1.5,
)


# ============================================================
# Layout
#
# Reserve the upper portion of the figure for:
#
#     Smart-charging participation
#     0%  22.2%  38.9%  61.1%  77.8%  100%
#
# ============================================================

fig.tight_layout(
    rect=[
        0.0,
        0.0,
        1.0,
        0.82,
    ],
    w_pad=2.0,
)


# ============================================================
# Save figure
# ============================================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

fig.savefig(
    OUTPUT_PNG,
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT_PDF,
    bbox_inches="tight",
)


print()
print(f"Saved PNG: {OUTPUT_PNG}")
print(f"Saved PDF: {OUTPUT_PDF}")


# ============================================================
# Print useful numerical summary
# ============================================================

print()
print("=" * 78)
print("MEAN PROFILE SUMMARY")
print("=" * 78)

for participation in participation_levels:

    subset = profiles[
        np.isclose(
            profiles["participation_percent"],
            participation,
        )
    ]

    max_ev = subset[
        "mean_ev_p_mw"
    ].max()

    max_grid = subset[
        "mean_grid_p_mw"
    ].max()

    print(
        f"{participation:6.1f}% participation | "
        f"max mean EV power = {max_ev:.4f} MW | "
        f"max mean grid import = {max_grid:.4f} MW"
    )


# ============================================================
# Show figure
# ============================================================

plt.show()