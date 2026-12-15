#!/usr/bin/env python3
"""Plot the frozen 500-seed lag audit; read only its checkpoint CSV.

Example from the repository root:
  python3 tools/navigation_validation/plot_rate_lag.py \
    --csv ../recovered/joint-rate-lag-audit-v1/checkpoints.csv \
    --output target/joint-rate-study/figures/joint_rate_lag

The prediction is used as recorded: no rescaling, fitted delay, smoothing,
new confidence interval, or estimator calculation is performed here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np


SELECTION = {"campaign": "validation", "scenario": "figure_eight_pitch_roll", "axis": "2"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_series(path):
    with path.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if all(row[key] == value for key, value in SELECTION.items())]
    if not rows:
        raise ValueError("No validation / figure_eight_pitch_roll / sensor-z rows")
    rows.sort(key=lambda row: float(row["epoch_s"]))
    for row in rows:
        if (int(row["requested_runs"]) != 500 or int(row["completed_runs"]) != 500
                or int(row["timing_rejections"]) != 0
                or json.loads(row["source_failures"]) or json.loads(row["population_issues"])):
            raise ValueError("The figure requires a complete, failure-free 500-seed population")
    hz = {float(row["imu_hz"]) for row in rows}
    if len(hz) != 1:
        raise ValueError("Inconsistent IMU cadence")
    epochs = np.array([float(row["epoch_s"]) for row in rows])
    observed = np.array([float(row["raw_rate_error_mean_rad_s"]) for row in rows])
    predicted = np.array([float(row["unfitted_lag_rad_s"]) for row in rows])
    interval = np.array([json.loads(row["raw_mean_conservative_interval95"]) for row in rows])
    recorded_residual = np.array([float(row["residual_mean_rad_s"]) for row in rows])
    corrected = np.array([float(row["corrected_rate_error_mean_rad_s"]) for row in rows])
    bias = np.array([float(row["gyro_bias_error_mean_rad_s"]) for row in rows])
    if (interval.shape != (len(rows), 2) or len(set(epochs)) != len(epochs)
            or not np.all(np.isfinite(np.column_stack(
                (epochs, observed, predicted, interval, recorded_residual, corrected, bias))))):
        raise ValueError("Invalid, nonfinite, or duplicate checkpoint values")
    if (np.any(interval[:, 0] > observed) or np.any(interval[:, 1] < observed)
            or not np.allclose(observed-predicted, recorded_residual, rtol=0., atol=1e-14)
            or not np.allclose(observed, corrected-bias, rtol=0., atol=1e-14)):
        raise ValueError("Inconsistent error definition, residual, or mean interval")
    if len(epochs) != 60 or not np.array_equal(epochs, np.arange(10., 601., 10.)):
        raise ValueError("The frozen figure requires all 60 checkpoints from 10 to 600 seconds")
    return epochs, observed, predicted, interval, hz.pop()


def make_figure(epochs, observed, predicted, interval, hz):
    plt.rcParams.update({
        "figure.facecolor": "#0b1220", "axes.facecolor": "#111c2e",
        "savefig.facecolor": "#0b1220", "text.color": "#e5edf7",
        "axes.labelcolor": "#d7e1ef", "xtick.color": "#c2cede",
        "ytick.color": "#c2cede", "axes.edgecolor": "#506078",
        "grid.color": "#63738a", "grid.alpha": .25, "font.size": 11,
        "font.family": "DejaVu Sans", "legend.facecolor": "#111c2e",
        "legend.edgecolor": "#506078", "svg.fonttype": "none",
        "svg.hashsalt": "imu-gnss-joint-rate-lag-v1",
    })
    cyan, orange, green = "#65c7ec", "#fb9873", "#92d8b2"
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.8), sharex=True,
                             gridspec_kw={"height_ratios": [1.12, 1.]})
    fig.subplots_adjust(left=.122, right=.978, bottom=.205, top=.815, hspace=.35)
    fig.text(.122, .965, "The fixed rate model predicts the structured mean error",
             fontsize=17, fontweight="bold", va="top")
    fig.text(.122, .925,
             f"Strong 3D figure-eight · sensor z axis · 500 independent seeds · {hz:g} Hz IMU",
             fontsize=11, color="#c2cede", va="top")

    observed_line, = axes[0].plot(epochs, observed, color=cyan, linestyle="none",
                                  marker="o", markersize=3.5, zorder=3,
                                  label="Observed ensemble mean error")
    prediction_line, = axes[0].plot(epochs, predicted, color=orange, linewidth=1.7,
                                    linestyle="--", zorder=2,
                                    label="Unfitted scalar random-walk prediction")
    fig.legend(handles=[observed_line, prediction_line], loc="upper left",
               bbox_to_anchor=(.115, .896), ncol=2, frameon=False,
               fontsize=10, handlelength=3.1, columnspacing=2.1)
    axes[0].set_title("A   Ensemble mean raw-rate error", loc="left", fontsize=12, pad=11)
    axes[0].set_ylabel("Mean error (rad/s)", labelpad=10)
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[0].yaxis.set_major_locator(MultipleLocator(.003))
    bound = max(np.max(np.abs(observed)), np.max(np.abs(predicted)))*1.14
    axes[0].set_ylim(-bound, bound)
    axes[0].axhline(0., color="#73849b", linewidth=.7, zorder=1)

    residual = observed-predicted
    residual_interval = interval-predicted[:, None]
    axes[1].axhline(0., color=green, linewidth=1.2, label="Zero residual", zorder=1)
    axes[1].errorbar(epochs, residual,
                     yerr=np.vstack((residual-residual_interval[:, 0],
                                     residual_interval[:, 1]-residual)),
                     fmt="o", markersize=3.5, color=cyan, ecolor="#589fbe",
                     elinewidth=1., capsize=2.1, capthick=.9,
                     label="Residual mean + conservative pointwise 95% interval", zorder=3)
    axes[1].set_title("B   Observed minus prediction · conservative pointwise 95% intervals",
                      loc="left", fontsize=12, pad=11)
    axes[1].set_ylabel("Residual mean (rad/s)", labelpad=10)
    axes[1].set_xlabel("Physical time (s)", labelpad=10)
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    axes[1].yaxis.set_major_locator(MultipleLocator(.0002))
    bound = np.max(np.abs(residual_interval))*1.24
    axes[1].set_ylim(-bound, bound)
    for axis in axes:
        axis.set_xlim(0, 605)
        axis.xaxis.set_major_locator(MultipleLocator(100))
        axis.grid(axis="both", linewidth=.65)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3, pad=6)

    footnotes = (
        "Raw-rate error = physical-rate error minus gyro-correction error; both use true minus estimate for the same aperture mean.",
        "No scaling or time shift is fitted. The line joins recorded 10 s checkpoints; the prediction omits GNSS feedback.",
        "All values are ensemble means, not individual-trial errors. Checkpoints are correlated; intervals are pointwise, not simultaneous.",
    )
    for y, text in zip((.112, .081, .05), footnotes, strict=True):
        fig.text(.122, y, text, fontsize=9.2, color="#b9c7da", va="top")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output prefix, without an extension")
    args = parser.parse_args()
    series = read_series(args.csv)
    epochs, observed, predicted, interval, hz = series
    fig = make_figure(*series)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    outputs = {extension: args.output.with_suffix("."+extension) for extension in ("png", "svg")}
    fig.savefig(outputs["png"], dpi=190, metadata={"Software": "plot_rate_lag.py"})
    fig.savefig(outputs["svg"], metadata={"Date": None, "Creator": "plot_rate_lag.py"})
    plt.close(fig)
    residual = observed-predicted
    provenance = {
        "schema_version": 1,
        "input": {"path": str(args.csv.resolve()), "sha256": sha256(args.csv)},
        "plot_source": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
        "selection": SELECTION, "independent_seeds": 500, "imu_hz": hz,
        "checkpoint_count": len(epochs), "checkpoint_range_s": [float(epochs[0]), float(epochs[-1])],
        "definitions": {
            "observed": "raw_rate_error_mean_rad_s",
            "prediction": "unfitted_lag_rad_s; used without fitting, rescaling, smoothing, or shifting",
            "residual": "raw_rate_error_mean_rad_s - unfitted_lag_rad_s",
            "residual_interval": "raw_mean_conservative_interval95 minus unfitted_lag_rad_s at each recorded epoch",
            "scope": "Ensemble means across independent seeds; correlated checkpoints; pointwise intervals only",
        },
        "descriptive_values_only": {
            "ensemble_raw_mean_rms_rad_s": float(np.sqrt(np.mean(observed**2))),
            "unfitted_residual_rms_rad_s": float(np.sqrt(np.mean(residual**2))),
            "max_abs_residual_rad_s": float(np.max(np.abs(residual))),
            "zero_inside_residual_intervals": int(np.count_nonzero(
                (interval[:, 0] <= predicted) & (predicted <= interval[:, 1]))),
        },
        "versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "outputs": {extension: {"path": str(path.resolve()), "sha256": sha256(path)}
                    for extension, path in outputs.items()},
    }
    args.output.with_suffix(".provenance.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False)+"\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
