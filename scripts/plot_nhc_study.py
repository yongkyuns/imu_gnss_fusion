"""Render the NHC covariance study figures from the archived checkpoint CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D


DATA = Path(__file__).resolve().parents[1] / "docs/_static/validation/nhc-study"
BACKGROUND = "#0b1220"
FOREGROUND = "#e2e8f0"
GRID = "#334155"
ERROR = "#67c1f2"
SIGMA = "#f7ad68"
STATE_LABELS = [
    "Position X", "Position Y", "Position Z",
    "Velocity X", "Velocity Y", "Velocity Z",
    "Attitude X", "Attitude Y", "Attitude Z",
    "Accel correction X", "Accel correction Y", "Accel correction Z",
    "Gyro correction X", "Gyro correction Y", "Gyro correction Z",
    "Mount roll", "Mount pitch", "Mount yaw",
    "GNSS time offset", "Antenna height", "Rear distance",
]


def load_csv(name):
    with (DATA / name).open() as source:
        return list(csv.DictReader(source))


def select(rows, profile, scenario, rate, epoch=None):
    return [
        row for row in rows
        if row["profile"] == profile
        and row["scenario"] == scenario
        and int(row["nhc_hz"]) == rate
        and (epoch is None or float(row["epoch_s"]) == epoch)
    ]


def save(fig, name):
    path = DATA / f"{name}.svg"
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def coverage_figure(rows, columns, name):
    values = []
    for _, profile, scenario, rate in columns:
        selected = sorted(select(rows, profile, scenario, rate, 150),
                          key=lambda row: int(row["coordinate"]))
        assert len(selected) == 21
        values.append([100 * float(row["coverage_95"]) for row in selected])

    # The pale band spans the 92–98% engineering range. Darker tones
    # emphasize undercoverage or overcoverage away from that range.
    cmap = LinearSegmentedColormap.from_list(
        "coverage",
        [(0.0, "#a72f36"), (0.50, "#f2ad88"), (0.72, "#fdf3d9"),
         (0.82, "#edf7e8"), (0.92, "#d3e7f5"), (1.0, "#6495c4")],
    )
    fig, ax = plt.subplots(figsize=(7.5, 8.0), layout="constrained")
    grid = ax.imshow(list(zip(*values)), cmap=cmap, norm=Normalize(74, 100),
                     aspect="auto")
    for col, data in enumerate(values):
        for row, value in enumerate(data):
            color = "white" if value < 80 else "#22313d"
            ax.text(col, row, f"{value:.1f}", ha="center", va="center",
                    fontsize=9.3, color=color)
    ax.set_xticks(range(len(columns)), [column[0] for column in columns])
    ax.xaxis.tick_top()
    ax.set_yticks(range(21), STATE_LABELS)
    ax.tick_params(length=0, pad=7)
    for boundary in [2.5, 5.5, 8.5, 11.5, 14.5, 17.5]:
        ax.axhline(boundary, color=BACKGROUND, linewidth=1.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(grid, ax=ax, location="bottom", shrink=0.74,
                           aspect=36, pad=0.035, ticks=[75, 80, 85, 90, 95, 100])
    colorbar.set_label("Empirical marginal 95% coverage (%)")
    colorbar.ax.axvline(95, color="#263847", linewidth=1.5)
    save(fig, name)


def profile_figure(rows):
    profiles = [
        ("Fixed NHC", "fixed"),
        ("Adaptive Y + Z", "adaptive_both"),
        ("Persistent adaptive", "adaptive_persistent"),
        ("Equivalent white", "white_equivalent"),
        ("Raw Gauss–Markov", "gm"),
        ("GM, considered distance", "gm_considered"),
        ("GM, broad remainder", "gm_broad_white"),
        ("Distance correction", "distance_corrected"),
        ("Rotation correction", "rotation_corrected"),
        ("Current Gauss–Markov", "final"),
        ("NHC withheld", "withheld"),
    ]
    selected = [select(rows, profile, "colored_nhc_outage", 10, 150)[0]
                for _, profile in profiles]
    y = list(range(len(profiles)))
    fig, (pos, nees) = plt.subplots(
        1, 2, figsize=(8.4, 5.6), sharey=True, layout="constrained",
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    for i, row in enumerate(selected):
        rmse, sigma = (float(row[key]) for key in ("pos_rmse_m", "pos_sigma_m"))
        pos.plot([rmse, sigma], [i, i], color="#7b8c9e", linewidth=2, zorder=1)
        pos.scatter(rmse, i, color=ERROR, s=36, zorder=2)
        pos.scatter(sigma, i, facecolor=BACKGROUND, edgecolor=SIGMA,
                    linewidth=1.5, s=43, zorder=2)
    nees.axvspan(0.973, 1.027, color="#284b42")
    nees.axvline(1, color="#81c7a5", linewidth=1.1)
    nees.scatter([float(row["nees_21"]) for row in selected], y,
                 color=ERROR, s=36, zorder=2)
    pos.set_yticks(y, [label for label, _ in profiles])
    pos.invert_yaxis()
    pos.set_xscale("log")
    pos.set_xlabel("3D position error / uncertainty (m)")
    nees.set_xlabel("Full NEES / 21")
    nees.set_xlim(0.7, 5.0)
    for ax in (pos, nees):
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    pos.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=ERROR, label="RMS error"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=BACKGROUND,
               markeredgecolor=SIGMA, label="RMS sigma"),
    ], loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2, frameon=False)
    save(fig, "profile-comparison")


def road_outage_figure(rows):
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.0), sharex=True,
                             layout="constrained")
    roads = [
        ("Graded and banked", "graded_road_outage", ERROR),
        ("With bumps", "bumpy_road_outage", SIGMA),
    ]
    metrics = [
        ("Position (m)", "pos_rmse_m", "pos_sigma_m"),
        ("Rear distance (m)", "rear_rmse_m", "rear_sigma_m"),
        ("Mount yaw (deg)", "mount_yaw_rmse_deg", "mount_yaw_sigma_deg"),
    ]
    for ax, (label, error, sigma) in zip(axes, metrics):
        ax.axvspan(30, 150, color="#18283b", zorder=0)
        for _, scenario, color in roads:
            series = sorted(select(rows, "final", scenario, 50),
                            key=lambda row: float(row["epoch_s"]))
            time = [float(row["epoch_s"]) for row in series]
            ax.plot(time, [float(row[error]) for row in series], color=color,
                    linewidth=1.9, marker="o", markersize=3)
            ax.plot(time, [float(row[sigma]) for row in series], color=color,
                    linewidth=1.6, linestyle="--")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, 170)
    axes[0].text(90, 0.93, "GNSS outage", transform=axes[0].get_xaxis_transform(),
                 ha="center", va="top", color="#cbd5e1", fontsize=9)
    axes[0].legend(handles=[
        Line2D([], [], color=color, label=label) for label, _, color in roads
    ] + [
        Line2D([], [], color=FOREGROUND, label="RMS error"),
        Line2D([], [], color=FOREGROUND, linestyle="--", label="RMS sigma"),
    ], loc="upper left", bbox_to_anchor=(0, 1.30), ncols=2, frameon=False)
    axes[-1].set_xlabel("Simulation time (s)")
    save(fig, "road-outage")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "nhc-study",
        "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
        "text.color": FOREGROUND, "axes.labelcolor": FOREGROUND,
        "xtick.color": FOREGROUND, "ytick.color": FOREGROUND,
        "axes.edgecolor": GRID,
    })
    states = load_csv("states.csv")
    checkpoints = load_csv("checkpoints.csv")
    profile_figure(checkpoints)
    coverage_figure(states, [
        ("Previous\n50 Hz", "previous_50hz", "colored_nhc_outage", 50),
        *[(f"{rate} Hz", "final", "colored_nhc_outage", rate)
          for rate in (5, 10, 20, 50, 100)],
    ], "rate-coverage")
    coverage_figure(states, [
        (f"{rate} Hz\n{label}", "final", scenario, rate)
        for rate in (10, 50)
        for label, scenario in (
            ("Planar", "colored_nhc_outage"),
            ("Graded", "graded_road_outage"),
            ("Bumps", "bumpy_road_outage"),
        )
    ], "road-coverage")
    road_outage_figure(checkpoints)
