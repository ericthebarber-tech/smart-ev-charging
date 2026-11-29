from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)


# ============================================================
# Configuration
# ============================================================

LOG_DIR = Path(
    "/Users/hepeng.li/ray_results/ieee34_evs/ppo/pid91655"
)

OUTPUT_PNG = LOG_DIR / "./figure_training_return_safety.png"
OUTPUT_PDF = LOG_DIR / "./figure_training_return_safety.pdf"


# TensorBoard scalar tags
RETURN_TAG = "train_episode/penalized_return"
SAFETY_TAG = "train_episode/safety"


# Logged safety = 10000 * C_safety
SAFETY_SCALE = 10000.0


# Moving average is used only for visualization
MOVING_AVERAGE_WINDOW = 50


# Very loose limits used only to remove obvious logging artifacts.
# Legitimate training spikes are retained.
RETURN_ARTIFACT_LIMIT = 100_000.0
SAFETY_ARTIFACT_LIMIT = 10.0


# ============================================================
# Find TensorBoard event files
# ============================================================

event_files = sorted(
    LOG_DIR.rglob("events.out.tfevents.*")
)

if not event_files:
    raise FileNotFoundError(
        f"No TensorBoard event files were found under:\n"
        f"{LOG_DIR}"
    )


print("TensorBoard event files found:")

for f in event_files:
    print("  ", f)


# ============================================================
# Read TensorBoard scalar data
# ============================================================

def load_scalar_from_event_files(
    event_files,
    tag,
):
    """
    Load one scalar tag from all TensorBoard event files.

    Returns
    -------
    pandas.DataFrame
        Columns:
            step
            value
            wall_time
    """

    records = []

    for event_file in event_files:

        print(f"\nReading: {event_file}")

        ea = EventAccumulator(
            str(event_file),
            size_guidance={
                "scalars": 0,
            },
        )

        ea.Reload()

        available_tags = ea.Tags().get(
            "scalars",
            [],
        )

        if tag not in available_tags:
            print(
                f"  Tag not found: {tag}"
            )
            continue

        events = ea.Scalars(tag)

        print(
            f"  {tag}: {len(events)} points"
        )

        for event in events:

            records.append(
                {
                    "step": int(event.step),
                    "value": float(event.value),
                    "wall_time": float(event.wall_time),
                }
            )

    if not records:
        raise KeyError(
            f"\nCould not find TensorBoard scalar tag:\n"
            f"    {tag}\n"
        )

    df = pd.DataFrame(records)

    # Sort by training step and wall time
    df = df.sort_values(
        ["step", "wall_time"]
    )

    # If training was resumed and the same step appears more
    # than once, retain the most recently written value.
    df = df.drop_duplicates(
        subset=["step"],
        keep="last",
    )

    df = (
        df.sort_values("step")
        .reset_index(drop=True)
    )

    return df


# ============================================================
# Load episode return
# ============================================================

return_df = load_scalar_from_event_files(
    event_files,
    RETURN_TAG,
)


# ============================================================
# Load safety cost
# ============================================================

safety_df = load_scalar_from_event_files(
    event_files,
    SAFETY_TAG,
)


print()
print("Loaded data:")
print(
    f"Episode-return points: {len(return_df)}"
)
print(
    f"Safety points:         {len(safety_df)}"
)


# ============================================================
# Convert logged safety back to C_safety
# ============================================================

safety_df["value"] = (
    safety_df["value"] / SAFETY_SCALE
)


# ============================================================
# Replace obvious corrupted points
# ============================================================

def replace_extreme_points_forward_fill(
    values,
    *,
    absolute_limit=None,
):
    """
    Replace obvious invalid/extreme points with the previous
    valid observation.

    This is intended only for isolated logging artifacts,
    not for ordinary training spikes.
    """

    x = np.asarray(
        values,
        dtype=float,
    ).copy()

    bad = ~np.isfinite(x)

    if absolute_limit is not None:
        bad |= (
            np.abs(x) > absolute_limit
        )

    cleaned = x.copy()

    # Mark artifacts as missing
    cleaned[bad] = np.nan

    # Replace with previous valid point.
    # bfill handles the unlikely case that the first point
    # itself is invalid.
    cleaned = (
        pd.Series(cleaned)
        .ffill()
        .bfill()
        .to_numpy()
    )

    return cleaned, bad


# ============================================================
# Clean episode return
# ============================================================

episode_return_clean, return_bad = (
    replace_extreme_points_forward_fill(
        return_df["value"].to_numpy(),
        absolute_limit=RETURN_ARTIFACT_LIMIT,
    )
)


# ============================================================
# Clean cumulative safety cost
# ============================================================

cumulative_safety_clean, safety_bad = (
    replace_extreme_points_forward_fill(
        safety_df["value"].to_numpy(),
        absolute_limit=SAFETY_ARTIFACT_LIMIT,
    )
)


print()
print("Artifact replacement:")

print(
    f"Episode-return points replaced: "
    f"{return_bad.sum()}"
)

print(
    f"Safety points replaced: "
    f"{safety_bad.sum()}"
)


# ============================================================
# Moving average
# ============================================================

def moving_average(
    values,
    window,
):
    """
    Centered moving average used only for visualization.
    """

    return (
        pd.Series(values)
        .rolling(
            window=window,
            center=True,
            min_periods=1,
        )
        .mean()
        .to_numpy()
    )


return_ma = moving_average(
    episode_return_clean,
    MOVING_AVERAGE_WINDOW,
)

safety_ma = moving_average(
    cumulative_safety_clean,
    MOVING_AVERAGE_WINDOW,
)


# ============================================================
# Training steps
# ============================================================

return_steps = (
    return_df["step"]
    .to_numpy()
)

safety_steps = (
    safety_df["step"]
    .to_numpy()
)


# ============================================================
# Create figure
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(8.6, 3.0),
)

ax1, ax2 = axes


# ============================================================
# (a) Episode return
# ============================================================

# Raw cleaned data
ax1.plot(
    return_steps,
    episode_return_clean,
    color="tab:blue",
    linewidth=0.45,
    alpha=0.18,
    zorder=1,
)


# Moving average
ax1.plot(
    return_steps,
    return_ma,
    color="tab:blue",
    linewidth=1.8,
    zorder=2,
)


# Zero reference
ax1.axhline(
    0,
    color="0.40",
    linestyle="--",
    linewidth=0.8,
    zorder=0,
)


ax1.set_xlabel(
    "Training step",
    fontsize=10,
)

ax1.set_ylabel(
    "(a) Episode return",
    fontsize=10,
    fontweight="bold",
    labelpad=8,
)


# ============================================================
# Episode-return y-axis:
#
# Instead of
#
#     -16000, -14000, ...
#
# display
#
#     -16, -14, ...
#
# and explicitly show ×10^3.
# ============================================================

ax1.yaxis.set_major_formatter(
    FuncFormatter(
        lambda y, pos: f"{y / 1000:g}"
    )
)


# Add ×10^3 near the upper-left of the plotting area.
ax1.text(
    0.01,
    1.015,
    r"$\times 10^3$",
    transform=ax1.transAxes,
    ha="left",
    va="bottom",
    fontsize=9,
)


# ============================================================
# (b) Cumulative safety cost
# ============================================================

# Raw cleaned data
ax2.plot(
    safety_steps,
    cumulative_safety_clean,
    color="tab:red",
    linewidth=0.45,
    alpha=0.18,
    zorder=1,
)


# Moving average
ax2.plot(
    safety_steps,
    safety_ma,
    color="tab:red",
    linewidth=1.8,
    zorder=2,
)


# Zero reference
ax2.axhline(
    0,
    color="0.40",
    linestyle="--",
    linewidth=0.8,
    zorder=0,
)


ax2.set_xlabel(
    "Training step",
    fontsize=10,
)

ax2.set_ylabel(
    r"(b) Cumulative $C_{\mathrm{safety}}$",
    fontsize=10,
    fontweight="bold",
    labelpad=8,
)


# ============================================================
# General appearance
# ============================================================

for ax in axes:

    ax.grid(
        alpha=0.18,
        linewidth=0.5,
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        axis="both",
        labelsize=9,
    )

    # Display training steps using scientific notation,
    # e.g. 0.0 ... 1.0 with ×10^5.
    ax.ticklabel_format(
        axis="x",
        style="sci",
        scilimits=(0, 0),
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


# ============================================================
# Improve scientific-notation appearance on x-axis
# ============================================================

for ax in axes:

    offset_text = ax.xaxis.get_offset_text()

    offset_text.set_fontsize(
        9
    )


# ============================================================
# Layout
# ============================================================

fig.tight_layout(
    w_pad=2.2,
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
print("Saved figures:")

print(
    f"  PNG: {OUTPUT_PNG}"
)

print(
    f"  PDF: {OUTPUT_PDF}"
)


# ============================================================
# Summary statistics
# ============================================================

print()
print("Episode return:")

print(
    f"  Minimum after artifact removal: "
    f"{np.min(episode_return_clean):.3f}"
)

print(
    f"  Final moving average: "
    f"{return_ma[-1]:.3f}"
)


print()
print("Cumulative C_safety:")

print(
    f"  Maximum after artifact removal: "
    f"{np.max(cumulative_safety_clean):.6f}"
)

print(
    f"  Final moving average: "
    f"{safety_ma[-1]:.6f}"
)


print()
print(
    f"Moving-average window: "
    f"{MOVING_AVERAGE_WINDOW} points"
)


# ============================================================
# Show
# ============================================================

plt.show()