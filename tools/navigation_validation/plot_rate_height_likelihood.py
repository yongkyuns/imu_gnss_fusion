#!/usr/bin/env python3
"""Plot the saved exact-likelihood rate/height experiment; no new inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def read_case(case):
    complete = case["complete_and_numerically_resolved_population"]
    induced = case["mean_induced_error_m"]
    coverage = case["equal_tailed95_coverage"]
    return {
        "ratio": case["assumed_rate_to_gyro_sigma_ratio"],
        "induced": 1000*induced["mean"],
        "induced_bounds": np.array(induced["interval95"])*1000
            if complete and induced.get("interval95") is not None else None,
        "coverage": coverage["probability"],
        "coverage_bounds": coverage.get("wilson95") if complete else None,
        "rms": 1000*case["actual_rms_error_m"],
        "sigma": 1000*case["posterior_rms_sigma_m"],
        "complete": complete,
    }


def interval_point(axis, x, y, bounds, color, marker, complete):
    if complete and bounds is not None:
        axis.errorbar(x, y, yerr=[[y-bounds[0]], [bounds[1]-y]], fmt=marker,
                      color=color, capsize=4, markersize=6, linewidth=1)
    else:
        axis.plot(x, y, marker if complete else "x", color=color, markersize=7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.summary.read_bytes()
    summary = json.loads(raw)
    cases = summary["cases"]
    settings = summary["settings"]
    matched = sorted((case for case in cases if case["truth_motion"] == "matched_iid_gaussian"),
                     key=lambda case: case["assumed_rate_to_gyro_sigma_ratio"])
    quiet = sorted((case for case in cases if case["truth_motion"] == "fixed_zero"
                    and case["assumed_rate_to_gyro_sigma_ratio"] > 0),
                   key=lambda case: case["assumed_rate_to_gyro_sigma_ratio"])
    controls = [case for case in cases if case["name"] == "zero_motion_correct_zero_prior"]
    if len(controls) != 1 or not matched or not quiet:
        raise ValueError("Expected matched, wrong-prior quiet, and one correct-zero-prior population")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(16, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(.22, 1))
    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    axes = [fig.add_subplot(grid[1, index]) for index in range(3)]
    blue, orange, gray = "#0072B2", "#D55E00", "#333333"
    populations = ((matched, blue, "Matched Gaussian motion and prior"),
                   (quiet, orange, "True zero motion; nonzero assumed rate prior"))
    for group, color, _ in populations:
        points = [read_case(case) for case in group]
        x = [point["ratio"] for point in points]
        axes[0].plot(x, [point["induced"] for point in points], color=color, linewidth=1)
        axes[1].plot(x, [point["coverage"] for point in points], color=color, linewidth=1)
        axes[2].plot(x, [point["rms"] for point in points], "o-", color=color, linewidth=1.6)
        axes[2].plot(x, [point["sigma"] for point in points], "s--", color=color,
                     markerfacecolor="white", linewidth=1.2)
        for point in points:
            interval_point(axes[0], point["ratio"], point["induced"], point["induced_bounds"], color, "o", point["complete"])
            interval_point(axes[1], point["ratio"], point["coverage"], point["coverage_bounds"], color, "o", point["complete"])
        if color == orange:
            for point in points:
                axes[0].annotate(f"{point['induced']:.2f} mm", (point["ratio"], point["induced"]),
                                 xytext=(-8, 13), textcoords="offset points", ha="right",
                                 fontsize=9, color=color)
    control = read_case(controls[0])
    interval_point(axes[0], 0, control["induced"], control["induced_bounds"], gray, "D", control["complete"])
    interval_point(axes[1], 0, control["coverage"], control["coverage_bounds"], gray, "D", control["complete"])
    axes[2].plot(0, control["rms"], "D", color=gray, markersize=6)
    axes[2].plot(0, control["sigma"], "s", color=gray, markerfacecolor="white", markersize=6)
    axes[0].axhline(0, color="#777777", linestyle=":", linewidth=1)
    axes[1].axhline(.95, color="#777777", linestyle=":", linewidth=1)
    axes[0].set(ylabel="Mean induced height error (mm)", title="Positive means a lower height estimate")
    axes[1].set(ylabel="Equal-tailed posterior 95% coverage", ylim=(.8, 1.015),
                title="Coverage across independent height truths")
    axes[2].set(ylabel="Height error / uncertainty (mm)",
                title="Solid: actual RMS; dashed: posterior RMS sigma")
    for axis in axes:
        axis.set_xticks([0, *settings["assumed_rate_to_gyro_sigma_ratios"]], ["0\ncontrol", ".25", ".5", "1"])
        axis.set_xlabel("Assumed rate sigma / gyro-noise sigma")
        axis.grid(alpha=.25)
        axis.margins(x=.09)
    axes[0].margins(y=.18)
    header.text(.5, 1, "Exact conditional likelihood: false height learning from a wrong motion prior",
                transform=header.transAxes, ha="center", va="top", fontsize=16)
    header.legend(handles=[Line2D([], [], color=color, marker="o", label=label)
                           for _, color, label in populations]
                  +[Line2D([], [], color=gray, marker="D", linestyle="none", label="True zero motion; correct zero-rate prior")],
                  loc="lower center", ncols=3, fontsize=9)
    numerical_note = ("All posterior integrals pass the frozen grid/range checks"
                      if all(case["complete_and_numerically_resolved_population"] for case in cases)
                      else "Incomplete/unresolved populations are descriptive; their intervals are suppressed")
    fig.supxlabel(
        f"{settings['runs']} seeds per case; height ~ N(1.4 m, (0.2 m)²); {settings['epochs']:,} independent epochs. "
        "Mean/coverage bars are pointwise 95% intervals; RMS curves are descriptive.\n"
        f"Cases share paired height/noise draws. {numerical_note}; no EKF is used.\n"
        "This independent-rate scalar control does not quantify the temporal full-navigation filter's bias.", fontsize=9)
    paths = []
    for suffix in ("png", "svg"):
        path = args.output/f"rate_height_likelihood.{suffix}"
        fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
        paths.append(str(path))
    plt.close(fig)
    manifest = {
        "summary": str(args.summary.resolve()), "summary_sha256": hashlib.sha256(raw).hexdigest(),
        "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "study_source_sha256": summary["source_sha256"], "protocol_sha256": summary["protocol_sha256"],
        "figures": paths, "scope": "Existing exact-likelihood outcomes only; no added inference or full-filter causal magnitude claim.",
    }
    (args.output/"figure_sources.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"files": paths}, indent=2))


if __name__ == "__main__":
    main()
