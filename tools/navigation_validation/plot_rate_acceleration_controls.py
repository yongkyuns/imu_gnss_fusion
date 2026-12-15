#!/usr/bin/env python3
"""Plot saved held-out height/navigation controls without comparing unlike rates."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_rate_acceleration import TITLES, footer, point_interval, save

METHODS = ("production_21", "held_rate_24", "rate_acceleration_27")
LABELS = ("Production\n21 states", "Rate only\n24 states", "Rate + acceleration\n27 states")
COLORS = ("#595959", "#0072B2", "#D55E00")


def height_figure(document, cases, scenarios, output, written, scope):
    fig, axes = plt.subplots(3, len(scenarios), squeeze=False, figsize=(15.5, 10.6), layout="constrained")
    for column, scenario in enumerate(scenarios):
        actual, reported, initial = [], [], []
        for index, method in enumerate(METHODS):
            height = cases[(method, scenario)]["height"]
            complete = document["complete_comparison_population"] and height["complete_population"]
            change = height["induced_error"]
            interval = change.get("interval95")
            point_interval(axes[0, column], index, 1000*change["mean"],
                           [1000*bound for bound in interval] if interval else None, COLORS[index], complete)
            coordinate = height["reported_height"]
            actual.append(1000*coordinate["rmse"])
            reported.append(1000*coordinate["predicted_rms_uncertainty"])
            initial.append(1000*height["initial_rmse_m"])
            coverage = coordinate["coverage_95"]
            bounds = coverage.get("wilson_95_pointwise")
            point_interval(axes[2, column], index, coverage["observed_probability"],
                           [bounds["lower"], bounds["upper"]] if bounds else None, COLORS[index], complete)
        x = np.arange(len(METHODS))
        axes[0, column].axhspan(-20, 20, color="#BBBBBB", alpha=.14)
        axes[0, column].axhline(0, color="#666666", linewidth=.8)
        axes[0, column].set(title=TITLES.get(scenario, scenario), ylabel="Mean induced height error (mm)")
        axes[1, column].bar(x-.17, actual, .34, color="#D55E00", alpha=.8, label="Actual RMS error")
        axes[1, column].bar(x+.17, reported, .34, color="#0072B2", alpha=.8, label="Reported RMS sigma")
        if np.allclose(initial, initial[0], rtol=0, atol=1e-9):
            axes[1, column].axhline(initial[0], color="#444444", linestyle=":", label="Initial actual RMS")
        axes[1, column].set_ylabel("Height error / uncertainty (mm)")
        axes[1, column].legend(fontsize=8)
        axes[2, column].axhline(.95, color="#666666", linestyle=":")
        axes[2, column].set(ylabel="Marginal 95% height coverage", ylim=(-.02, 1.04))
        for axis in axes[:, column]:
            axis.set_xticks(x, LABELS, fontsize=8)
            axis.grid(axis="y", alpha=.25)
    protocol = document["protocol"]
    fig.suptitle(f"Fresh held-out height comparison: {protocol['runs']} paired seeds per method and maneuver, {protocol['duration_s']} s", fontsize=15)
    footer(fig, "Induced error = final minus initial truth−estimate error; shading marks the declared ±20 mm guard, not a passed equivalence test.\n"
           "Mean/coverage intervals are pointwise per-method summaries; paired contrasts remain in the saved analysis. ×: incomplete/descriptive population.", scope)
    save(fig, output, "held_out_height_controls", written)


def navigation_figure(document, cases, scenarios, output, written, scope):
    fig, axes = plt.subplots(len(scenarios), 1, squeeze=False, figsize=(15.0, 10.0), layout="constrained")
    labels = [f"{group}\n{axis}" for group in ("p", "v", "att", "b_acc", "b_gyro", "mount") for axis in ("x", "y", "z")]
    labels += ["delay", "height", "rear"]
    for row, scenario in enumerate(scenarios):
        axis = axes[row, 0]
        for index, method in enumerate(METHODS):
            # Derived car attitude reuses indices6–8; it is not another core state.
            coordinates = sorted((value for value in cases[(method, scenario)]["navigation_coordinates"]
                                  if value["group"] != "car_attitude_fixed_ned"),
                                 key=lambda value: value["coordinate"])
            if [value["coordinate"] for value in coordinates] != list(range(21)):
                raise ValueError("Expected all 21 navigation coordinates in each method/maneuver")
            x = np.arange(21)+(index-1)*.21
            means = [value["coverage95"] for value in coordinates]
            lower, upper, incomplete = [], [], []
            for value in coordinates:
                complete = document["complete_comparison_population"] and value["complete_population"]
                lower.append(value["coverage95"]-value["coverage95_lower"] if complete and value["coverage95_lower"] is not None else np.nan)
                upper.append(value["coverage95_upper"]-value["coverage95"] if complete and value["coverage95_upper"] is not None else np.nan)
                incomplete.append(not complete)
            axis.errorbar(x, means, yerr=[lower, upper], fmt="o", color=COLORS[index], capsize=2,
                          elinewidth=.8, markersize=4, label=LABELS[index].replace("\n", " "))
            if any(incomplete):
                axis.plot(x[incomplete], np.array(means)[incomplete], "x", color=COLORS[index])
        axis.axhline(.95, color="#666666", linestyle=":")
        for boundary in (2.5, 5.5, 8.5, 11.5, 14.5, 17.5, 18.5, 19.5):
            axis.axvline(boundary, color="#DDDDDD", linewidth=.6)
        axis.set(title=TITLES.get(scenario, scenario), ylabel="Marginal 95% coverage", ylim=(-.02, 1.04))
        axis.set_xticks(np.arange(21), labels, fontsize=9)
        axis.grid(axis="y", alpha=.25)
        axis.legend(fontsize=8, ncols=3, loc="lower center")
    fig.suptitle(f"Fresh held-out navigation uncertainty: all 21 error coordinates, {document['protocol']['runs']} seeds", fontsize=15)
    footer(fig, "Pointwise Wilson intervals across independent seeds; methods and coordinates are not extra independent replicates or simultaneous tests.\n"
           "Attitude and mount denote rotation-error coordinates. These are final navigation marginals; old aperture-rate and new endpoint-rate states are not compared.", scope)
    save(fig, output, "held_out_navigation_coverage", written)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--numerical-gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw, gate_raw = args.summary.read_bytes(), args.numerical_gate.read_bytes()
    document, gate = json.loads(raw), json.loads(gate_raw)
    cases = {(case["method"], case["scenario"]): case for case in document["cases"]}
    if len(cases) != len(document["cases"]):
        raise ValueError("Duplicate method/maneuver in control summary")
    scenarios = document["protocol"]["cases"]
    for scenario in scenarios:
        for method in METHODS:
            if (method, scenario) not in cases:
                raise ValueError(f"Missing declared method/maneuver: {method}, {scenario}")
    scope = ("Joint acceleration reference: the broader matched numerical gate FAILED; these are conditional deterministic stress results."
             if gate.get("status") == "fail" else
             "Numerical scope is limited to the supplied refinement population; these deterministic stresses do not establish global qualification.")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    written = []
    height_figure(document, cases, scenarios, args.output, written, scope)
    navigation_figure(document, cases, scenarios, args.output, written, scope)
    manifest = {
        "summary": str(args.summary.resolve()), "summary_sha256": hashlib.sha256(raw).hexdigest(),
        "numerical_gate": str(args.numerical_gate.resolve()), "numerical_gate_sha256": hashlib.sha256(gate_raw).hexdigest(),
        "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "plot_helper_sha256": hashlib.sha256(Path(__file__).with_name("plot_rate_acceleration.py").read_bytes()).hexdigest(),
        "complete_comparison_population": document["complete_comparison_population"], "figures": written,
        "scope": "Existing per-method height/navigation summaries. Paired inference is retained separately; unlike old/new motion-rate coordinates are not compared.",
    }
    (args.output/"figure_sources.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"files": written}, indent=2))


if __name__ == "__main__":
    main()
