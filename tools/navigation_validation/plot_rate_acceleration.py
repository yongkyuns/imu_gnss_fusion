#!/usr/bin/env python3
"""Scientific figures from saved rate/acceleration summaries only.

Example:
  python tools/navigation_validation/plot_rate_acceleration.py \
    --summary target/rate-acceleration-study/matched-analysis-v1/summary.json \
    --summary target/rate-acceleration-study/discovery-analysis-v1/summary.json \
    --output target/rate-acceleration-study/figures-v1

No estimator runs or new statistical inference occur here. Confidence limits
come from the supplied pointwise analysis and are suppressed for incomplete
populations. Missing data are gaps, never zero errors. Each output is PNG/SVG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MATCHED = "matched_stochastic_motion_and_prior"
STRESS = "deterministic_motion_stress"
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#595959"]
AXES = ("x", "y", "z")
TITLES = {
    "matched_motion": "Matched motion and prior",
    "figure_eight": "Planar deterministic motion",
    "figure_eight_pitch_roll": "3D deterministic motion",
    "rate_transitions": "Quiet/moving deterministic transitions",
}


def finite(value):
    return value is not None and math.isfinite(float(value))


def value_or_nan(value):
    return float(value) if finite(value) else np.nan


def method_key(case):
    return (float(case["q_j"]), int(case["integration_substeps"]))


def method_label(case, counts=True):
    result = f"q={case['q_j']:.4g}, m={case['integration_substeps']}"
    if counts:
        result += f", {case['completed_runs']}/{case['requested_runs']} seeds"
    return result


def color_map(cases):
    keys = sorted({method_key(case) for case in cases})
    return {key: PALETTE[i % len(PALETTE)] for i, key in enumerate(keys)}


def save(fig, output, stem, written):
    for suffix in ("png", "svg"):
        path = output / f"{stem}.{suffix}"
        fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
        written.append(str(path))
    plt.close(fig)


def footer(fig, text, qualification_note):
    fig.supxlabel(text + ("\n" + qualification_note if qualification_note else ""), fontsize=9)


def joint_nees_figure(cases, colors, output, written, qualification_note):
    cases = [case for case in cases if case["kind"] == MATCHED]
    if not cases:
        return
    fig, axis = plt.subplots(figsize=(11.5, 5.6), layout="constrained")
    reference_seen, has_incomplete = set(), False
    for case in cases:
        points = case["checkpoints"]
        times = np.array([point["epoch_s"] for point in points])
        scores = np.array([value_or_nan(point["joint27"].get("nees_per_dimension")) for point in points])
        complete = np.array([point["joint27"]["complete_population"] for point in points])
        color = colors[method_key(case)]
        axis.plot(times, scores, ".-", color=color, label=method_label(case), markersize=7)
        if np.any(~complete & np.isfinite(scores)):
            has_incomplete = True
            axis.plot(times[~complete], scores[~complete], "x", color=color, markersize=9)
        bounds = [point["joint27"].get("gaussian_reference95")
                  if good else None for point, good in zip(points, complete)]
        key = tuple((float(t), *(bound or [None, None])) for t, bound in zip(times, bounds))
        if any(bound is not None for bound in bounds) and key not in reference_seen:
            lower = [value_or_nan(bound[0]) if bound else np.nan for bound in bounds]
            upper = [value_or_nan(bound[1]) if bound else np.nan for bound in bounds]
            axis.fill_between(times, lower, upper, color="#999999", alpha=.16,
                              label=f"95% pointwise Gaussian reference, N={case['requested_runs']}")
            reference_seen.add(key)
    axis.axhline(1, color="#333333", linewidth=1, linestyle=":")
    axis.set(xlabel="Physical time (s)", ylabel="Mean full 27-state NEES / 27",
             title="Matched motion and prior: complete joint covariance score")
    axis.legend(fontsize=8, ncols=2)
    axis.grid(alpha=.3)
    footer(fig, "Independent units: seeds. The reference assumes calibrated Gaussian errors; nonlinear navigation remains approximate.\n"
           "q: angular-jerk density (rad²/s⁵); m: numerical substeps, not new sensor measurements."
           + ("  × marks an incomplete population: descriptive only." if has_incomplete else ""),
           qualification_note)
    save(fig, output, "matched_joint_nees", written)


def coverage_figure(cases, colors, output, written, qualification_note):
    cases = [case for case in cases if case["kind"] == MATCHED]
    if not cases:
        return
    fig = plt.figure(figsize=(14.0, 8.6), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(.26, 1, 1))
    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    axes = np.array([[fig.add_subplot(grid[row+1, column]) for column in range(3)]
                     for row in range(2)])
    for coordinate, axis in enumerate(axes.flat):
        for case in cases:
            points = case["checkpoints"]
            times, means, lower, upper, incomplete = [], [], [], [], []
            for point in points:
                motion = point["motion"]
                datum = motion["coordinates"][coordinate]["coverage95"]
                mean = datum.get("observed_probability")
                bounds = datum.get("wilson_95_pointwise") if motion["complete_population"] else None
                times.append(point["epoch_s"])
                means.append(value_or_nan(mean))
                lower.append(float(mean)-bounds["lower"] if finite(mean) and bounds else np.nan)
                upper.append(bounds["upper"]-float(mean) if finite(mean) and bounds else np.nan)
                incomplete.append(not motion["complete_population"])
            color = colors[method_key(case)]
            axis.errorbar(times, means, yerr=[lower, upper], fmt=".-", color=color,
                          capsize=2, elinewidth=.8, markersize=5,
                          label=method_label(case) if coordinate == 0 else None)
            bad = np.array(incomplete) & np.isfinite(means)
            if np.any(bad):
                axis.plot(np.array(times)[bad], np.array(means)[bad], "x", color=color, markersize=8)
        quantity = "Endpoint rate" if coordinate < 3 else "Component acceleration"
        axis.set(title=f"{quantity}: sensor {AXES[coordinate % 3]}", ylim=(-.02, 1.04),
                 xlabel="Physical time (s)", ylabel="Observed marginal 95% coverage")
        axis.axhspan(.92, .98, color="#BBBBBB", alpha=.14)
        axis.axhline(.95, color="#444444", linestyle=":", linewidth=1)
        axis.grid(alpha=.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    header.legend(handles, labels, loc="lower center", ncols=min(3, len(labels)), fontsize=8)
    header.text(.5, 1, "Matched motion and prior: rate and acceleration uncertainty",
                ha="center", va="top", fontsize=15, transform=header.transAxes)
    footer(fig, "Bars are pointwise 95% Wilson intervals across independent seeds; axes and epochs are not additional replicates.\n"
           "Shading is the declared 92–98% engineering range, not a universal guarantee. ×: incomplete/descriptive population; no interval.",
           qualification_note)
    save(fig, output, "matched_motion_coverage", written)


def block_norm(point, start, field):
    values = [coordinate.get(field) for coordinate in point["motion"]["coordinates"][start:start+3]]
    return math.sqrt(sum(float(value)**2 for value in values)) if all(finite(v) for v in values) else np.nan


def matched_height_checkpoints(cases, colors, output, written, qualification_note):
    cases = [case for case in cases if case["kind"] == MATCHED]
    if not cases:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), layout="constrained")
    for case in cases:
        times, actual, reported, coverage, lower, upper, incomplete = [], [], [], [], [], [], []
        for point in case["checkpoints"]:
            navigation = point.get("navigation", {})
            coordinates = navigation.get("coordinates", [])
            datum = coordinates[19] if len(coordinates) == 21 else {}
            complete = navigation.get("complete_population", False)
            value = datum.get("coverage95", {})
            mean = value.get("observed_probability")
            bounds = value.get("wilson_95_pointwise") if complete else None
            times.append(point["epoch_s"])
            actual.append(value_or_nan(datum.get("rmse")))
            reported.append(value_or_nan(datum.get("predicted_rms_sigma")))
            coverage.append(value_or_nan(mean))
            lower.append(float(mean)-bounds["lower"] if finite(mean) and bounds else np.nan)
            upper.append(bounds["upper"]-float(mean) if finite(mean) and bounds else np.nan)
            incomplete.append(not complete)
        color = colors[method_key(case)]
        axes[0].plot(times, actual, ".-", color=color, label=method_label(case))
        axes[0].plot(times, reported, "--", color=color)
        axes[1].errorbar(times, coverage, yerr=[lower, upper], fmt=".-", color=color,
                         capsize=3, elinewidth=.8, markersize=5)
        bad = np.array(incomplete)
        if np.any(bad):
            axes[0].plot(np.array(times)[bad], np.array(actual)[bad], "x", color=color)
            axes[1].plot(np.array(times)[bad], np.array(coverage)[bad], "x", color=color)
    axes[0].set(yscale="log", xlabel="Physical time (s)", ylabel="Height error / uncertainty (m, logarithmic)",
                title="Solid: actual RMS; dashed: reported RMS sigma")
    axes[0].legend(fontsize=8)
    axes[1].axhspan(.92, .98, color="#BBBBBB", alpha=.14)
    axes[1].axhline(.95, color="#444444", linestyle=":", linewidth=1)
    axes[1].set(xlabel="Physical time (s)", ylabel="Observed marginal 95% height coverage",
                ylim=(-.02, 1.04), title="Fixed-checkpoint coverage and pointwise Wilson intervals")
    for axis in axes:
        axis.grid(alpha=.3)
    fig.suptitle("Matched motion and prior: height uncertainty at every checkpoint", fontsize=15)
    footer(fig, "Every saved fixed checkpoint is shown; favorable final or full-state scores do not replace marginal checkpoint tests.\n"
           "Independent units are seeds. Shading: declared 92–98% engineering range. ×: incomplete/descriptive; intervals suppressed.",
           qualification_note)
    save(fig, output, "matched_height_checkpoints", written)


def deterministic_figure(cases, colors, output, written, qualification_note):
    cases = [case for case in cases if case["kind"] == STRESS]
    scenarios = sorted({case["scenario"] for case in cases})
    if not scenarios:
        return
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(14.0, 3.8*len(scenarios)),
                             squeeze=False, layout="constrained")
    for row, scenario in enumerate(scenarios):
        selected = [case for case in cases if case["scenario"] == scenario]
        for column, (start, name, units) in enumerate(((0, "Endpoint rate", "rad/s"), (3, "Acceleration", "rad/s²"))):
            axis = axes[row, column]
            for case in selected:
                points = case["checkpoints"]
                times = [point["epoch_s"] for point in points]
                actual = [block_norm(point, start, "rmse") for point in points]
                reported = [block_norm(point, start, "predicted_rms_sigma") for point in points]
                color = colors[method_key(case)]
                axis.plot(times, actual, color=color, label=method_label(case), linewidth=1.8)
                axis.plot(times, reported, color=color, linestyle="--", linewidth=1.2)
                bad = np.array([not point["motion"]["complete_population"] for point in points])
                if np.any(bad):
                    axis.plot(np.array(times)[bad], np.array(actual)[bad], "x", color=color, markersize=7)
            axis.set(title=f"{TITLES.get(scenario, scenario)} — {name}", xlabel="Physical time (s)",
                     ylabel=f"Vector-norm RMS / reported scale ({units})")
            axis.grid(alpha=.3)
            axis.legend(fontsize=8)
    fig.suptitle("Deterministic motion stress: actual error and reported uncertainty", fontsize=15)
    footer(fig, "Solid: sqrt(E[||error||²]); dashed: sqrt(E[trace(P_block)]). These are physical-unit scales, not joint coverage.\n"
           "The maneuvers are outside the stochastic motion-prior population. Every plotted method is retained; ×: incomplete/descriptive.",
           qualification_note)
    save(fig, output, "deterministic_motion_error", written)


def whitening_figures(cases, epoch, output, written, qualification_note):
    if epoch is None:
        return
    for case in (case for case in cases if case["kind"] == MATCHED):
        points = [point for point in case["checkpoints"] if abs(point["epoch_s"]-epoch) < 1e-9]
        if len(points) != 1:
            raise ValueError(f"Expected one saved whitening epoch {epoch} in {case['campaign']}")
        joint = points[0]["joint27"]
        diagnostic = joint.get("whitened_error_diagnostics")
        if diagnostic is None:
            raise ValueError("Whitening figure requires the saved full-matrix diagnostic")
        matrix = np.asarray(diagnostic["second_moment"], dtype=float)
        if matrix.shape != (27, 27) or not np.all(np.isfinite(matrix)):
            raise ValueError("Invalid saved 27-dimensional second-moment matrix")
        delta = matrix-np.eye(27)
        limit = float(np.max(np.abs(delta))) or 1.0
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), layout="constrained")
        color = axes[0].imshow(delta, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        axes[0].set(title="Empirical E[wwᵀ] − I", xlabel="Cholesky-whitened coordinate index",
                    ylabel="Cholesky-whitened coordinate index", xticks=[0, 6, 12, 18, 26], yticks=[0, 6, 12, 18, 26])
        fig.colorbar(color, ax=axes[0], label="Second-moment difference", shrink=.85)
        eigenvalues = diagnostic["second_moment_eigenvalues"]
        axes[1].plot(np.arange(1, 28), eigenvalues, ".-", color="#0072B2", markersize=6)
        axes[1].axhline(1, color="#666666", linestyle=":")
        axes[1].set(title="Sorted empirical second-moment eigenvalues", xlabel="Eigenvalue rank",
                    ylabel="Eigenvalue")
        axes[1].grid(alpha=.25)
        observed = diagnostic["frobenius_squared_second_moment_minus_identity"]
        expected = diagnostic["iid_gaussian_expected_frobenius_squared"]
        axes[1].text(.04, .96, f"||E[wwᵀ] − I||²_F = {observed:.4f}\nFinite-N Gaussian expectation: {expected:.4f}",
                     transform=axes[1].transAxes, va="top", fontsize=9,
                     bbox={"facecolor": "white", "alpha": .85, "edgecolor": "#CCCCCC"})
        fig.suptitle(f"Matched covariance directions: {method_label(case)}, t={epoch:g} s", fontsize=14)
        footer(fig, "Descriptive matrix and spectrum across independent seeds; neither entries nor selected directions are simultaneous tests.\n"
               "Finite ensembles have eigenvalue spread even with correct covariance. The stated Frobenius expectation assumes iid N(0,I) errors.",
               qualification_note)
        first_seed = case.get("settings", {}).get("first_seed", "unspecified")
        stem = (f"matched_whitening_q{case['q_j']:.5g}_m{case['integration_substeps']}"
                f"_n{case['requested_runs']}_s{first_seed}_t{epoch:g}").replace(".", "p")
        save(fig, output, stem, written)


def height_data(case):
    if case["kind"] == MATCHED:
        point = max(case["checkpoints"], key=lambda point: point["epoch_s"])
        navigation = point.get("navigation", {})
        coordinates = navigation.get("coordinates", [])
        if len(coordinates) != 21:
            return None
        height = coordinates[19]
        return dict(mean=height["mean_error"], rmse=height["rmse"],
                    sigma=height["predicted_rms_sigma"], coverage=height["coverage95"],
                    complete=navigation["complete_population"], epoch=point["epoch_s"])
    height = case.get("height", {})
    coordinate = height.get("reported_height")
    if not coordinate:
        return None
    complete = height.get("complete_population", False)
    return dict(mean={"mean": coordinate["mean_error"],
                      "interval95": height.get("final_error", {}).get("interval95") if complete else None},
                rmse=coordinate["rmse"], sigma=coordinate["predicted_rms_uncertainty"],
                coverage=coordinate["coverage_95"], complete=complete,
                epoch=height["epoch_s"])


def point_interval(axis, x, value, interval, color, complete):
    if not finite(value):
        axis.text(x, .03, "missing", transform=axis.get_xaxis_transform(),
                  rotation=90, ha="center", fontsize=8, color="#666666")
        return
    if complete and interval:
        axis.errorbar(x, value, yerr=[[max(0., value-interval[0])],
                                     [max(0., interval[1]-value)]],
                      fmt="o", color=color, capsize=4, markersize=6)
    else:
        axis.plot(x, value, "o" if complete else "x", color=color, markersize=7)


def height_figures(cases, colors, output, written, qualification_note):
    for kind, stem, heading in ((MATCHED, "matched_height_summary", "Matched motion and prior"),
                                (STRESS, "deterministic_height_summary", "Deterministic motion stress")):
        selected = [case for case in cases if case["kind"] == kind]
        scenarios = sorted({case["scenario"] for case in selected})
        if not scenarios:
            continue
        fig, axes = plt.subplots(3, len(scenarios), figsize=(max(7.5, 5.3*len(scenarios)), 10.5),
                                 squeeze=False, layout="constrained")
        for column, scenario in enumerate(scenarios):
            population = [case for case in selected if case["scenario"] == scenario]
            labels, actual, sigma = [], [], []
            for x, case in enumerate(population):
                labels.append(method_label(case, counts=False)
                              + f"\n{case['completed_runs']}/{case['requested_runs']} seeds")
                datum = height_data(case)
                if datum is None:
                    actual.append(np.nan); sigma.append(np.nan)
                    for axis in axes[:, column]:
                        axis.text(x, .03, "missing", transform=axis.get_xaxis_transform(),
                                  rotation=90, ha="center", fontsize=8)
                    continue
                complete = datum["complete"] and case["case_population_complete"]
                color = colors[method_key(case)]
                point_interval(axes[0, column], x, datum["mean"].get("mean"),
                               datum["mean"].get("interval95"), color, complete)
                actual.append(value_or_nan(datum["rmse"]))
                sigma.append(value_or_nan(datum["sigma"]))
                coverage = datum["coverage"]
                bounds = coverage.get("wilson_95_pointwise") if complete else None
                point_interval(axes[2, column], x, coverage.get("observed_probability"),
                               [bounds["lower"], bounds["upper"]] if bounds else None,
                               color, complete)
            x = np.arange(len(population))
            axes[1, column].bar(x-.18, actual, .36, label="Actual RMS error", color="#D55E00", alpha=.85)
            axes[1, column].bar(x+.18, sigma, .36, label="Reported RMS sigma", color="#0072B2", alpha=.85)
            axes[0, column].axhline(0, color="#444444", linewidth=.8)
            axes[2, column].axhspan(.92, .98, color="#BBBBBB", alpha=.18)
            axes[2, column].axhline(.95, color="#444444", linestyle=":", linewidth=1)
            axes[2, column].set_ylim(-.02, 1.04)
            durations = sorted({float(case["duration_s"]) for case in population})
            duration = "/".join(f"{v:g}" for v in durations)
            axes[0, column].set_title(f"{TITLES.get(scenario, scenario)}\nFinal epoch {duration} s")
            axes[0, column].set_ylabel("Mean height error: truth − estimate (m)")
            axes[1, column].set_ylabel("Height RMS error / uncertainty (m)")
            axes[2, column].set_ylabel("Observed marginal 95% coverage")
            axes[1, column].legend(fontsize=8)
            for axis in axes[:, column]:
                axis.set_xticks(x, labels, rotation=20, ha="right", fontsize=8)
                axis.grid(axis="y", alpha=.3)
        fig.suptitle(f"{heading}: antenna-height error and uncertainty", fontsize=15)
        footer(fig, "Final signed error is shown here; it is not the paired initial-to-final induced-error selection statistic.\n"
               "Mean bars: pointwise seed-based intervals; coverage bars: pointwise Wilson intervals. ×: incomplete/descriptive, with intervals suppressed.",
               qualification_note)
        save(fig, output, stem, written)


def load_cases(paths, substeps):
    records, provenance, seen = [], [], {}
    for path in paths:
        document = json.loads(path.read_text())
        cases = document.get("cases")
        if not isinstance(cases, list):
            raise ValueError(f"Expected an analyzed summary with cases[]: {path}")
        provenance.append({"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "input_errors": document.get("input_errors", [])})
        for case in cases:
            if case.get("kind") not in (MATCHED, STRESS):
                continue
            if substeps is not None and case["integration_substeps"] != substeps:
                continue
            key = (case["campaign"], case["kind"], case["scenario"], case["q_j"],
                   case["integration_substeps"], case["requested_runs"],
                   case.get("settings", {}).get("first_seed"), case["duration_s"])
            encoded = json.dumps(case, sort_keys=True, allow_nan=False)
            if key in seen:
                if seen[key] != encoded:
                    raise ValueError(f"Conflicting summaries for population {key}")
                continue
            seen[key] = encoded
            records.append(case)
    if not records:
        raise ValueError("No existing supported populations match the requested summaries/substeps")
    records.sort(key=lambda case: (case["kind"], case["scenario"], *method_key(case),
                                   case["requested_runs"], case["campaign"]))
    return records, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="append", type=Path, required=True,
                        help="Existing analyzed summary.json; repeat to combine stages")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--substeps", type=int,
                        help="Optional explicit filter for a frozen numerical resolution")
    parser.add_argument("--numerical-gate", type=Path,
                        help="Existing refinement receipt to annotate the numerical qualification scope")
    parser.add_argument("--whitening-epoch", type=float,
                        help="Optional saved epoch for descriptive full27 second-moment matrices")
    args = parser.parse_args()
    cases, provenance = load_cases(args.summary, args.substeps)
    numerical_gate, qualification_note = None, ""
    if args.numerical_gate is not None:
        data = args.numerical_gate.read_bytes()
        receipt = json.loads(data)
        status = receipt.get("status")
        if status not in ("pass", "fail"):
            raise ValueError("Expected an explicit pass/fail numerical refinement receipt")
        numerical_gate = {
            "path": str(args.numerical_gate.resolve()),
            "sha256": hashlib.sha256(data).hexdigest(),
            "status": status, "gate": receipt.get("gate"),
            "chosen_integration_substeps": receipt.get("chosen_integration_substeps"),
        }
        qualification_note = (
            "Numerical qualification: the supplied refinement gate FAILED; the reference resolution is not automatically qualified."
            if status == "fail" else
            "Numerical scope: the supplied population passed its stated refinement gate; this does not establish global convergence."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "medium", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    colors, written = color_map(cases), []
    joint_nees_figure(cases, colors, args.output, written, qualification_note)
    coverage_figure(cases, colors, args.output, written, qualification_note)
    matched_height_checkpoints(cases, colors, args.output, written, qualification_note)
    deterministic_figure(cases, colors, args.output, written, qualification_note)
    height_figures(cases, colors, args.output, written, qualification_note)
    whitening_figures(cases, args.whitening_epoch, args.output, written, qualification_note)
    manifest = {
        "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": provenance, "figures": written,
        "numerical_refinement": numerical_gate,
        "populations": [{key: case.get(key) for key in (
            "campaign", "kind", "scenario", "q_j", "integration_substeps", "requested_runs",
            "completed_runs", "case_population_complete", "timing_rejections")}
            for case in cases],
        "scope": "Visualization of existing analyzed outcomes only. Confidence limits are inherited pointwise references, not simultaneous bands. Incomplete population references are suppressed; descriptive values are marked. No axes/time pooling or estimator selection is performed.",
    }
    (args.output/"figure_sources.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"populations": len(cases), "files": written}, indent=2))


if __name__ == "__main__":
    main()
