from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

RESULTS_DIR = Path("./results_smart_participation")

INPUT_FILE = (
    RESULTS_DIR / "participation_paper_summary.csv"
)

OUTPUT_PNG = (
    RESULTS_DIR / "figure_participation_hypothesis.png"
)

OUTPUT_PDF = (
    RESULTS_DIR / "figure_participation_hypothesis.pdf"
)


# ============================================================
# Load data
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Could not find:\n{INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print(f"Using: {INPUT_FILE}")
print("Summary columns:")
print(df.columns.tolist())


# ============================================================
# Columns produced by
# evaluate_smart_charging_participation_current.py
# ============================================================

PARTICIPATION_COL = "actual_participation_percent"

PEAK_REDUCTION_COL = (
    "mean_peak_reduction_vs_0pct_percent"
)

TARGET_SUCCESS_COL = "target_met_percent"


# ============================================================
# Verify required columns
# ============================================================

required_columns = [
    PARTICIPATION_COL,
    PEAK_REDUCTION_COL,
    TARGET_SUCCESS_COL,
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise KeyError(
        "\nMissing required columns in "
        f"{INPUT_FILE}:\n"
        f"{missing_columns}\n\n"
        "Available columns:\n"
        f"{df.columns.tolist()}"
    )


# ============================================================
# Convert to numeric
# ============================================================

for col in required_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )


# Remove rows missing required values
df = (
    df
    .dropna(subset=required_columns)
    .sort_values(PARTICIPATION_COL)
    .reset_index(drop=True)
)


if len(df) == 0:
    raise ValueError(
        "No valid rows remain after cleaning the data."
    )


# ============================================================
# Print values used in the figure
# ============================================================

print()
print("=" * 70)
print("DATA USED FOR FIG. 5")
print("=" * 70)

print(
    df[
        [
            PARTICIPATION_COL,
            PEAK_REDUCTION_COL,
            TARGET_SUCCESS_COL,
        ]
    ].to_string(index=False)
)


# ============================================================
# Extract plotting arrays
# ============================================================

participation = df[
    PARTICIPATION_COL
].to_numpy()

peak_reduction = df[
    PEAK_REDUCTION_COL
].to_numpy()

target_success = df[
    TARGET_SUCCESS_COL
].to_numpy()


# ============================================================
# Create figure
# ============================================================

# Wide, relatively flat format suitable for a two-column paper.
fig, axes = plt.subplots(
    1,
    2,
    figsize=(9.0, 3.3),
)

ax1, ax2 = axes


# ============================================================
# Panel (a)
# Peak-demand reduction vs participation
# ============================================================

ax1.plot(
    participation,
    peak_reduction,
    marker="o",
    markersize=6,
    linewidth=2.0,
    color="tab:blue",
)

# Zero-reference line
ax1.axhline(
    y=0.0,
    color="0.45",
    linestyle="--",
    linewidth=1.0,
    zorder=0,
)

ax1.set_xlabel(
    "Smart-charging participation (%)",
    fontsize=10,
)

ax1.set_ylabel(
    "(a) Peak-demand reduction (%)",
    fontsize=10,
    fontweight="bold",
)

ax1.set_xlim(
    -3,
    103,
)

ax1.set_xticks(
    [0, 20, 40, 60, 80, 100]
)

# Give the data a little vertical space
peak_min = min(
    0.0,
    peak_reduction.min(),
)

peak_max = max(
    0.0,
    peak_reduction.max(),
)

peak_range = peak_max - peak_min

if peak_range == 0:
    peak_range = 1.0

ax1.set_ylim(
    peak_min - 0.06 * peak_range,
    peak_max + 0.12 * peak_range,
)

ax1.grid(
    alpha=0.20,
    linewidth=0.5,
)

ax1.set_axisbelow(True)


# ============================================================
# Panel (b)
# EV target-SOC success vs participation
# ============================================================

ax2.plot(
    participation,
    target_success,
    marker="o",
    markersize=6,
    linewidth=2.0,
    color="tab:green",
)

ax2.set_xlabel(
    "Smart-charging participation (%)",
    fontsize=10,
)

ax2.set_ylabel(
    "(b) EV target-SOC success (%)",
    fontsize=10,
    fontweight="bold",
)

ax2.set_xlim(
    -3,
    103,
)

ax2.set_xticks(
    [0, 20, 40, 60, 80, 100]
)


# ------------------------------------------------------------
# Automatically choose a useful y-range.
#
# We do NOT force 0-100 because target success is expected
# to be close to 100%, and doing so would hide the differences.
# ------------------------------------------------------------

success_min = target_success.min()
success_max = target_success.max()

success_range = success_max - success_min

if success_range < 0.5:
    # Prevent an excessively narrow axis.
    success_range = 0.5

lower_limit = max(
    0.0,
    success_min - 0.20 * success_range,
)

upper_limit = min(
    100.2,
    success_max + 0.20 * success_range,
)

# Make sure 100% is visible when values are close to 100%.
if success_max >= 98.0:
    upper_limit = 100.1

ax2.set_ylim(
    lower_limit,
    upper_limit,
)

# Optional 100% reference line
ax2.axhline(
    y=100.0,
    color="0.45",
    linestyle="--",
    linewidth=1.0,
    zorder=0,
)

ax2.grid(
    alpha=0.20,
    linewidth=0.5,
)

ax2.set_axisbelow(True)


# ============================================================
# General appearance
# ============================================================

for ax in axes:

    ax.tick_params(
        axis="both",
        labelsize=9,
    )

    # Thin borders for paper formatting
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


# No title inside the figure.
# The paper caption will explain the figure.

fig.tight_layout(
    w_pad=2.0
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
# Print paper-relevant numerical summary
# ============================================================

print()
print("=" * 70)
print("PAPER-RELEVANT SUMMARY")
print("=" * 70)

for _, row in df.iterrows():

    participation_value = row[
        PARTICIPATION_COL
    ]

    peak_value = row[
        PEAK_REDUCTION_COL
    ]

    success_value = row[
        TARGET_SUCCESS_COL
    ]

    print(
        f"{participation_value:6.1f}% participation | "
        f"peak reduction = {peak_value:7.3f}% | "
        f"target-SOC success = {success_value:7.3f}%"
    )


# ============================================================
# Show figure
# ============================================================

plt.show()