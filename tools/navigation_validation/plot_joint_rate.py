"""Scientific figures from saved reports; no estimator/statistical changes."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2


def cases(path):
    return {c["scenario"]: c for c in json.loads(path.read_text())["cases"]}


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "svg"]:
        fig.savefig(path.with_suffix("."+extension), dpi=190, bbox_inches="tight")
    plt.close(fig)


def discovery(root, output):
    methods = [("Production", "production-discovery"),
               (r"$q=10^{-6}$", "joint-rate-1e-06"),
               (r"$q=10^{-4}$", "joint-rate-1e-04"),
               (r"$q=10^{-2}$", "joint-rate-1e-02")]
    reports = [cases(root/name/"report.json") for _, name in methods]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
    for col, (case, title) in enumerate([
        ("figure_eight", "Planar motion: weak height information"),
        ("figure_eight_pitch_roll", "3D motion: strong height information")]):
        h = [r[case]["checkpoints"][-1]["state"]["coordinates"][19] for r in reports]
        x = np.arange(4)
        axis = axes[0, col]
        axis.bar(x-.18, [v["rmse"] for v in h], .36, color="#fb9873", label="Actual RMS error")
        axis.bar(x+.18, [v["predicted_rms_uncertainty"] for v in h], .36,
                 color="#65c7ec", label="Reported RMS sigma")
        axis.set(yscale="log", ylim=(.01, 1.3), title=title,
                 ylabel="Antenna-height error / uncertainty (m)", xticks=x,
                 xticklabels=[name for name, _ in methods])
        axis.grid(axis="y", which="both")
        axis.legend(fontsize=9)
        axis = axes[1, col]
        coverage = np.array([v["coverage_95"]["observed_probability"] for v in h])
        intervals = np.array([[v["coverage_95"]["wilson_95_pointwise"][k]
                               for k in ["lower", "upper"]] for v in h])
        axis.axhspan(.92, .98, color="#92d8b2", alpha=.15, label="Engineering range 92–98%")
        axis.axhline(.95, color="#92d8b2", linewidth=1.2)
        axis.errorbar(x, coverage, yerr=[coverage-intervals[:, 0], intervals[:, 1]-coverage],
                      fmt="o", color="#f4d186", capsize=4, markersize=6)
        axis.set(ylim=(-.04, 1.05), ylabel="Observed 95% height coverage", xticks=x,
                 xticklabels=[name for name, _ in methods])
        axis.grid(axis="y")
    fig.suptitle("Joint rate model: motion tuning changes error and confidence\n"
                 "32 paired runs per case · 600 s · 100 Hz IMU / 2 Hz GNSS", fontsize=16)
    fig.supxlabel("q is physical rate random-walk density (rad²/s³); gyro sensor noise is unchanged.\n"
                  "Coverage bars: 95% Wilson intervals; shaded band: 92–98% engineering range. Discovery does not qualify deployment.", fontsize=10)
    save(fig, output/"joint_rate_discovery")


def validation(root, output):
    reports = [cases(root/name/"report.json") for name in ["production", "joint-rate-1e-04"]]
    fig, axes = plt.subplots(2, 1, figsize=(14, 8.8), constrained_layout=True)
    labels = ["pX", "pY", "pZ", "vX", "vY", "vZ", "θX", "θY", "θZ",
              "baX", "baY", "baZ", "bgX", "bgY", "bgZ", "mX", "mY", "mZ",
              "clock", "height", "rear"]
    for axis, case, title in zip(axes, ["figure_eight", "figure_eight_pitch_roll"],
                                ["Planar motion", "3D motion"]):
        for report, color, label, shift in zip(reports, ["#fb9873", "#65c7ec"],
                                               ["Production", "Joint rate q=10⁻⁴"], [-.17, .17]):
            state = report[case]["checkpoints"][-1]["state"]
            value = np.sqrt([c["mean_squared_normalized_error"] for c in state["coordinates"]])
            axis.bar(np.arange(21)+shift, value, .34, color=color, label=label)
        n = reports[1][case]["completed_runs"]
        bounds = np.sqrt(chi2.ppf([.025, .975], n)/n)
        axis.axhspan(*bounds, color="#92d8b2", alpha=.2, label="95% pointwise Gaussian reference")
        axis.axhline(1, color="#92d8b2", linewidth=1)
        for edge in [2.5, 5.5, 8.5, 11.5, 14.5, 17.5]:
            axis.axvline(edge, color="#506078", linewidth=.6)
        axis.set(title=title, xticks=np.arange(21), xticklabels=labels,
                 ylabel="RMS standardized error", yscale="log")
        axis.grid(axis="y", which="both")
        axis.legend(fontsize=9, loc="upper left")
    n = reports[1]["figure_eight"]["completed_runs"]
    fig.suptitle(f"Final covariance calibration at 600 s · {n} held-out runs per case\n"
                 "Values above 1 indicate errors larger than the reported uncertainty", fontsize=15)
    fig.supxlabel("Position, velocity and sensor rotation errors: ECEF; biases: sensor axes; mounting: car axes.\n"
                  "Rotations use SO(3) tangent errors. Pointwise reference assumes calibrated Gaussian errors; no suite-wide claim.", fontsize=10)
    save(fig, output/"joint_rate_validation")


def transitions(root, output):
    case = cases(root/"joint-rate-1e-04/report.json")["rate_transitions"]
    grouped = {}
    for record in case["joint_rate_checkpoints"]:
        grouped.setdefault(record["epoch_s"], []).append(record)
    epochs, coverage, rate_nees, joint_nees = [], [], [], []
    for epoch, records in sorted(grouped.items()):
        error = np.array([r["error_rad_s"] for r in records])
        covariance = np.array([r["covariance_rad2_s2"] for r in records])
        sigma = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
        epochs.append(epoch)
        coverage.append(np.mean(np.abs(error) <= 1.959963984540054*sigma, axis=0))
        rate_nees.append(np.mean([e@np.linalg.solve(p, e) for e, p in zip(error, covariance)])/3)
        joint_nees.append(np.mean([r["joint_nees"] for r in records])/24)
    coverage = np.array(coverage)
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.2), constrained_layout=True, sharex=True)
    for axis in axes:
        axis.axvspan(0, 120, color="#8c9ab2", alpha=.12)
        axis.axvspan(480, 600, color="#8c9ab2", alpha=.12)
        for edge in [120, 150, 450, 480]:
            axis.axvline(edge, color="#73849b", linewidth=.8, linestyle=":")
        axis.grid(axis="y")
        axis.set_xlim(0, 600)
    for i, color in enumerate(["#65c7ec", "#f4d186", "#fb9873"]):
        axes[0].plot(epochs, coverage[:, i], ".-", color=color,
                     label=f"Sensor {'xyz'[i]} rate", markersize=4)
    axes[0].axhline(.95, color="#92d8b2", linewidth=1.2, label="Nominal 95%")
    axes[0].set(ylabel="Observed 95% coverage", ylim=(.25, 1.04),
                title="Rate uncertainty loses coverage during changing motion")
    axes[0].legend(fontsize=10, ncol=4, loc="lower center")
    axes[1].plot(epochs, rate_nees, ".-", color="#fb9873", label="Rate marginal NEES / 3")
    axes[1].plot(epochs, joint_nees, ".-", color="#65c7ec", label="Joint NEES / 24")
    axes[1].plot([c["epoch_s"] for c in case["checkpoints"]],
                 [c["state"]["full_state"]["normalized_mean_nees"] for c in case["checkpoints"]],
                 color="#f4d186", linewidth=1.2, label="Navigation NEES / 21")
    axes[1].axhline(1, color="#92d8b2", linewidth=1.2)
    n = case["completed_runs"]
    axes[1].axhspan(*(chi2.ppf([.025, .975], 3*n)/(3*n)), color="#fb9873", alpha=.09)
    axes[1].set(xlabel="Physical time (s)", ylabel="Normalized ensemble NEES",
                title="A final checkpoint misses the transient mismatch")
    axes[1].legend(fontsize=10, loc="upper left")
    fig.suptitle(f"Quiet → 3D motion → quiet · {n} independent runs\n"
                 "Fixed joint-rate density q=10⁻⁴ rad²/s³", fontsize=16)
    fig.supxlabel("Shaded time intervals are quiet; ramps are 120–150 s and 450–480 s.\n"
                  "Each point uses independent trials at one checkpoint. The horizontal band is the pointwise rate-NEES reference.", fontsize=10)
    save(fig, output/"joint_rate_transients")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--validation", action="store_true")
    group.add_argument("--transitions", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"figure.facecolor":"#0b1220", "axes.facecolor":"#111c2e",
        "savefig.facecolor":"#0b1220", "text.color":"#e5edf7", "axes.labelcolor":"#d7e1ef",
        "xtick.color":"#c2cede", "ytick.color":"#c2cede", "axes.edgecolor":"#506078",
        "grid.color":"#63738a", "grid.alpha":.25, "font.size":11,
        "legend.facecolor":"#111c2e", "legend.edgecolor":"#506078", "svg.fonttype":"none"})
    selected = transitions if args.transitions else validation if args.validation else discovery
    selected(args.root, args.output)


if __name__ == "__main__":
    main()
