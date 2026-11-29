from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

RESULTS_DIR = Path("./results_selected_methods")

STEP_FILES = {
    "Uncontrolled":
        RESULTS_DIR / "uncontrolled_step_metrics.csv",

    "Lowest-price":
        RESULTS_DIR / "lowest_price_step_metrics.csv",

    "DRL-Based Smart Charging":
        RESULTS_DIR / "dreamerv3_step_metrics.csv",

    "Perfect-Foresight":
        RESULTS_DIR / "perfect_foresight_step_metrics.csv",
}

SOC_FILE = (
    RESULTS_DIR / "drl_daily_departure_soc_statistics.csv"
)

OUTPUT_PNG = (
    RESULTS_DIR / "figure_ev_charging_and_departure_soc.png"
)

OUTPUT_PDF = (
    RESULTS_DIR / "figure_ev_charging_and_departure_soc.pdf"
)


# ============================================================
# Plot settings
# ============================================================

# Keep the same method colors used in the other figures.
METHOD_COLORS = {
    "Uncontrolled": "tab:blue",
    "Lowest-price": "tab:orange",
    "DRL-Based Smart Charging": "tab:green",
    "Perfect-Foresight": "tab:red",
}

METHOD_ORDER = [
    "Uncontrolled",
    "Lowest-price",
    "DRL-Based Smart Charging",
    "Perfect-Foresight",
]


# ============================================================
# Load step-level data
# ============================================================

step_data = {}

for method, file_path in STEP_FILES.items():

    if not file_path.exists():
        raise FileNotFoundError(
            f"Could not find:\n{file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        "clock_hour",
        "ev_p_mw",
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{file_path.name} is missing columns: {missing}"
        )

    # Make sure values are numeric.
    df["clock_hour"] = pd.to_numeric(
        df["clock_hour"],
        errors="coerce",
    )

    df["ev_p_mw"] = pd.to_numeric(
        df["ev_p_mw"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["clock_hour", "ev_p_mw"]
    )

    step_data[method] = df

    print(
        f"Loaded {method}: "
        f"{len(df)} step records"
    )


# ============================================================
# Calculate mean EV charging profile
# ============================================================

profile_rows = []

for method in METHOD_ORDER:

    df = step_data[method]

    # Mean EV charging power for each half-hour clock time
    # across the entire one-year test set.
    profile = (
        df.groupby("clock_hour", as_index=False)["ev_p_mw"]
          .mean()
          .rename(
              columns={
                  "ev_p_mw": "mean_ev_p_mw"
              }
          )
    )

    profile["method"] = method

    # --------------------------------------------------------
    # Re-map time axis
    #
    # Simulation episode:
    #
    # 8 AM -> ... -> midnight -> ... -> 8 AM next day
    #
    # Original clock_hour:
    # 0, 0.5, ..., 7.5, 8, ..., 23.5
    #
    # New plotting coordinate:
    # 8, ..., 23.5, 24, ..., 31.5
    # --------------------------------------------------------

    profile["plot_hour"] = profile["clock_hour"].where(
        profile["clock_hour"] >= 8.0,
        profile["clock_hour"] + 24.0,
    )

    profile = profile.sort_values(
        "plot_hour"
    )

    profile_rows.append(profile)


profile_df = pd.concat(
    profile_rows,
    ignore_index=True,
)


# ============================================================
# Load daily departure SOC
# ============================================================

if not SOC_FILE.exists():
    raise FileNotFoundError(
        f"Could not find:\n{SOC_FILE}"
    )

soc_df = pd.read_csv(SOC_FILE)

print()
print(f"Using SOC file: {SOC_FILE}")
print("SOC columns:", soc_df.columns.tolist())


# ------------------------------------------------------------
# Identify day column
# ------------------------------------------------------------

if "day" in soc_df.columns:
    day_col = "day"

elif "test_day" in soc_df.columns:
    day_col = "test_day"

elif "day_index" in soc_df.columns:
    day_col = "day_index"

else:
    soc_df["day"] = range(len(soc_df))
    day_col = "day"


# ------------------------------------------------------------
# Identify mean departure SOC column
# ------------------------------------------------------------

possible_soc_columns = [
    "mean_departure_soc_percent",
    "mean_departure_soc",
    "daily_mean_departure_soc",
    "mean_final_soc_percent",
]

soc_col = None

for candidate in possible_soc_columns:
    if candidate in soc_df.columns:
        soc_col = candidate
        break

if soc_col is None:
    raise KeyError(
        "Could not find the mean departure SOC column. "
        f"Available columns are: "
        f"{soc_df.columns.tolist()}"
    )


# Convert to numeric.
soc_df[day_col] = pd.to_numeric(
    soc_df[day_col],
    errors="coerce",
)

soc_df[soc_col] = pd.to_numeric(
    soc_df[soc_col],
    errors="coerce",
)

soc_df = (
    soc_df
    .dropna(
        subset=[day_col, soc_col]
    )
    .sort_values(day_col)
    .reset_index(drop=True)
)


# ============================================================
# Create figure
# ============================================================

fig, (ax1, ax2) = plt.subplots(
    2,
    1,
    figsize=(9.0, 5.0),
    gridspec_kw={
        "height_ratios": [1.0, 1.0],
        "hspace": 0.38,
    },
)


# ============================================================
# Panel (a): Mean EV charging profile
# ============================================================

for method in METHOD_ORDER:

    method_df = profile_df[
        profile_df["method"] == method
    ]

    ax1.plot(
        method_df["plot_hour"],
        method_df["mean_ev_p_mw"],
        label=method,
        color=METHOD_COLORS[method],
        linewidth=1.7,
    )


# ------------------------------------------------------------
# Time axis:
# 8 AM -> next-day 8 AM
# ------------------------------------------------------------

ax1.set_xlim(
    8,
    32,
)

ax1.set_xticks(
    [
        8,
        12,
        16,
        20,
        24,
        28,
        32,
    ]
)

ax1.set_xticklabels(
    [
        "8 AM",
        "12 PM",
        "4 PM",
        "8 PM",
        "12 AM",
        "4 AM",
        "8 AM",
    ]
)

ax1.set_xlabel(
    "Time of day",
    fontsize=10,
)

ax1.set_ylabel(
    "EV charging power (MW)",
    fontsize=10,
)


# ------------------------------------------------------------
# Legend
# ------------------------------------------------------------

ax1.legend(
    loc="upper right",
    fontsize=8,
    ncol=2,
    frameon=True,
)


# ------------------------------------------------------------
# Panel label
# ------------------------------------------------------------

ax1.text(
    0.01,
    0.94,
    "(a)",
    transform=ax1.transAxes,
    fontsize=11,
    fontweight="bold",
    va="top",
)


# ------------------------------------------------------------
# Grid
# ------------------------------------------------------------

ax1.grid(
    alpha=0.20,
    linewidth=0.5,
)

ax1.set_axisbelow(True)

ax1.tick_params(
    axis="both",
    labelsize=9,
)

for spine in ax1.spines.values():
    spine.set_linewidth(0.8)


# ============================================================
# Panel (b): Daily mean departure SOC
# ============================================================

ax2.bar(
    soc_df[day_col],
    soc_df[soc_col],
    width=0.82,
    color="tab:blue",
    edgecolor="none",
    zorder=2,
)


# ------------------------------------------------------------
# 80% target line
# ------------------------------------------------------------

target_soc = 80.0
target_color = "tab:red"

ax2.axhline(
    target_soc,
    color=target_color,
    linestyle="--",
    linewidth=1.4,
    zorder=3,
)


# Target label inside the plotting area.
ax2.annotate(
    "80% target",
    xy=(1.0, target_soc),
    xycoords=("axes fraction", "data"),
    xytext=(-7, -5),
    textcoords="offset points",
    ha="right",
    va="top",
    fontsize=9,
    color=target_color,
)


# ------------------------------------------------------------
# Axes
# ------------------------------------------------------------

ax2.set_xlabel(
    "Test day",
    fontsize=10,
)

ax2.set_ylabel(
    "Mean departure SOC (%)",
    fontsize=10,
)

n_days = len(soc_df)

ax2.set_xlim(
    0,
    n_days,
)

ax2.set_ylim(
    77.5,
    80.25,
)

ax2.set_xticks(
    list(
        range(
            0,
            n_days + 1,
            50,
        )
    )
)

ax2.set_yticks(
    [
        78.0,
        78.5,
        79.0,
        79.5,
        80.0,
    ]
)


# ------------------------------------------------------------
# Panel label
# ------------------------------------------------------------

ax2.text(
    0.01,
    0.94,
    "(b)",
    transform=ax2.transAxes,
    fontsize=11,
    fontweight="bold",
    va="top",
)


# ------------------------------------------------------------
# Grid
# ------------------------------------------------------------

# Horizontal only because 365 vertical bars
# already make the panel visually dense.
ax2.grid(
    axis="y",
    alpha=0.20,
    linewidth=0.5,
    zorder=0,
)

ax2.set_axisbelow(True)

ax2.tick_params(
    axis="both",
    labelsize=9,
)

for spine in ax2.spines.values():
    spine.set_linewidth(0.8)


# ============================================================
# Layout
# ============================================================

# No figure title.
# The paper caption will explain both panels.

fig.subplots_adjust(
    left=0.10,
    right=0.985,
    top=0.98,
    bottom=0.10,
    hspace=0.40,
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

print()
print(f"Saved PNG: {OUTPUT_PNG}")
print(f"Saved PDF: {OUTPUT_PDF}")


# ============================================================
# Summary statistics
# ============================================================

print()
print("Departure SOC summary:")

print(
    f"Mean across test days: "
    f"{soc_df[soc_col].mean():.3f}%"
)

print(
    f"Minimum daily mean: "
    f"{soc_df[soc_col].min():.3f}%"
)

print(
    f"Maximum daily mean: "
    f"{soc_df[soc_col].max():.3f}%"
)


# ============================================================
# Display
# ============================================================

plt.show()