#!/usr/bin/env python3
"""Exact scalar height inference with a declared independent latent-rate prior.

This is a causal model check, not a full-filter benchmark. The protocol and
source snapshot are written before any study draws. Every seed and numerical
failure is retained. Existing output files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import cumulative_trapezoid, simpson
from scipy.stats import norm, t


SETTINGS = {
    "runs": 500,
    "first_seed": 58001,
    "epochs": 1200,
    "height_prior_mean_m": 1.4,
    "height_prior_sigma_m": 0.2,
    "gyro_intensity_rad2_s": 4e-7,
    "aperture_s": 0.01,
    "velocity_sigma_mps": 0.08,
    "assumed_rate_to_gyro_sigma_ratios": [0.25, 0.5, 1.0],
    "base_grid_prior_sigmas": 12,
    "extended_grid_prior_sigmas": 18,
    "coarse_grid_step_m": 0.001,
    "fine_grid_step_m": 0.0005,
    "numerical_gates": {
        "coarse_fine_mean_difference_m": 1e-7,
        "coarse_fine_relative_variance_difference": 1e-6,
        "coarse_fine_quantile_difference_m": 5e-6,
        "extended_mass_outside_base_grid": 1e-10,
        "base_extended_mean_difference_m": 1e-9,
        "base_extended_variance_difference_m2": 1e-10,
        "base_extended_quantile_difference_m": 1e-8,
    },
    "random_generator": "numpy.random.Generator(PCG64)",
    "stream_xor_salts": {
        "height_prior": 0x4845494748543031,
        "physical_rate": 0x5241544554523031,
        "gyro_noise": 0x4759524F4E4F3031,
        "velocity_noise": 0x56454C4E4F493031,
    },
}


def write_new(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grids(settings):
    mean, sigma = settings["height_prior_mean_m"], settings["height_prior_sigma_m"]
    result = []
    for width, step in (
        (settings["base_grid_prior_sigmas"], settings["coarse_grid_step_m"]),
        (settings["base_grid_prior_sigmas"], settings["fine_grid_step_m"]),
        (settings["extended_grid_prior_sigmas"], settings["fine_grid_step_m"]),
    ):
        half = width*sigma
        count = round(2*half/step)
        result.append(np.linspace(mean-half, mean+half, count+1))
    return result


def conditional_rate(assumed_sigma, gyro_variance):
    rate_variance = assumed_sigma**2
    gain = rate_variance/(rate_variance+gyro_variance)
    return gain, rate_variance*gyro_variance/(rate_variance+gyro_variance)


def sufficient_statistics(gyro, velocity):
    return {
        "count": int(len(gyro)),
        "sum_velocity_squared": float(velocity @ velocity),
        "sum_gyro_velocity": float(gyro @ velocity),
        "sum_gyro_squared": float(gyro @ gyro),
    }


def log_likelihood(height, statistics, gain, conditional_variance, velocity_variance):
    variance = velocity_variance+height*height*conditional_variance
    residual_sum = (statistics["sum_velocity_squared"]
                    - 2*height*gain*statistics["sum_gyro_velocity"]
                    + height*height*gain*gain*statistics["sum_gyro_squared"])
    return (-0.5*statistics["count"]*np.log(variance)
            -0.5*residual_sum/variance)


def posterior_on_grid(grid, statistics, assumed_sigma, settings):
    gyro_variance = settings["gyro_intensity_rad2_s"]/settings["aperture_s"]
    velocity_variance = settings["velocity_sigma_mps"]**2
    gain, conditional_variance = conditional_rate(assumed_sigma, gyro_variance)
    prior_mean, prior_sigma = settings["height_prior_mean_m"], settings["height_prior_sigma_m"]
    log_weight = (log_likelihood(grid, statistics, gain, conditional_variance, velocity_variance)
                  -0.5*((grid-prior_mean)/prior_sigma)**2)
    weight = np.exp(log_weight-np.max(log_weight))
    normalizer = simpson(weight, x=grid)
    if not np.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("Non-finite or nonpositive posterior normalization")
    density = weight/normalizer
    mean = float(simpson(grid*density, x=grid))
    variance = float(simpson((grid-mean)**2*density, x=grid))
    cdf = cumulative_trapezoid(density, grid, initial=0)
    cdf /= cdf[-1]
    quantiles = np.interp([.025, .975], cdf, grid)
    base_half = settings["base_grid_prior_sigmas"]*prior_sigma
    base_lower, base_upper = prior_mean-base_half, prior_mean+base_half
    left, right = grid <= base_lower, grid >= base_upper
    outside = 0.0
    if np.count_nonzero(left) > 1:
        outside += float(simpson(density[left], x=grid[left]))
    if np.count_nonzero(right) > 1:
        outside += float(simpson(density[right], x=grid[right]))
    if not (np.isfinite(mean) and np.isfinite(variance) and variance > 0
            and np.all(np.isfinite(quantiles)) and quantiles[0] < quantiles[1]):
        raise ValueError("Invalid posterior moment or quantile")
    return {
        "mean_m": mean, "variance_m2": variance,
        "equal_tailed95_m": quantiles.tolist(),
        "mass_outside_base_grid": outside,
    }


def quadrature(statistics, assumed_sigma, settings, integration_grids):
    coarse, fine, extended = [posterior_on_grid(grid, statistics, assumed_sigma, settings)
                              for grid in integration_grids]
    differences = {
        "coarse_fine_mean_difference_m": abs(coarse["mean_m"]-fine["mean_m"]),
        "coarse_fine_relative_variance_difference":
            abs(coarse["variance_m2"]-fine["variance_m2"])/fine["variance_m2"],
        "coarse_fine_quantile_difference_m": float(np.max(np.abs(
            np.array(coarse["equal_tailed95_m"])-fine["equal_tailed95_m"]))),
        "extended_mass_outside_base_grid": extended["mass_outside_base_grid"],
        "base_extended_mean_difference_m": abs(fine["mean_m"]-extended["mean_m"]),
        "base_extended_variance_difference_m2": abs(fine["variance_m2"]-extended["variance_m2"]),
        "base_extended_quantile_difference_m": float(np.max(np.abs(
            np.array(fine["equal_tailed95_m"])-extended["equal_tailed95_m"]))),
    }
    failures = [name for name, value in differences.items()
                if not np.isfinite(value) or value > settings["numerical_gates"][name]]
    return extended, {"passed": not failures, "failures": failures, "differences": differences}, coarse, fine


def mean_interval(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    half = float(t.ppf(.975, len(values)-1)*np.std(values, ddof=1)/math.sqrt(len(values)))
    return {"mean": mean, "interval95": [mean-half, mean+half]}


def coverage_interval(covered, count):
    proportion = covered/count
    z = norm.ppf(.975)
    divisor = 1+z*z/count
    middle = (proportion+z*z/(2*count))/divisor
    half = z*math.sqrt(proportion*(1-proportion)/count+z*z/(4*count*count))/divisor
    return {"covered": int(covered), "count": count, "probability": proportion,
            "wilson95": [max(0.0, middle-half), min(1.0, middle+half)]}


def quiet_expected_score(height, gain, conditional_variance, gyro_variance, velocity_variance, epochs):
    variance = velocity_variance+height*height*conditional_variance
    return (-epochs*height*(gain*gain*gyro_variance*velocity_variance
                           +height*height*conditional_variance**2)/variance**2)


def self_test():
    integration_grids = grids(SETTINGS)
    statistics = sufficient_statistics(np.array([-.1, .2]), np.array([-.04, .09]))
    posterior, checks, _, _ = quadrature(statistics, 0.0, SETTINGS, integration_grids)
    expected_quantiles = SETTINGS["height_prior_mean_m"]+SETTINGS["height_prior_sigma_m"]*norm.ppf([.025, .975])
    assert checks["passed"], checks
    assert abs(posterior["mean_m"]-1.4) < 1e-13
    assert abs(posterior["variance_m2"]-.04) < 1e-13
    assert np.max(np.abs(np.array(posterior["equal_tailed95_m"])-expected_quantiles)) < 1e-6

    gyro_variance, assumed_sigma, velocity_variance = .04, .3, .04
    gain, variance = conditional_rate(assumed_sigma, gyro_variance)
    height, gyro, velocity = 1.4, .17, .05
    nodes, weights = np.polynomial.hermite.hermgauss(80)
    rates = gain*gyro+math.sqrt(2*variance)*nodes
    integrated_density = float(weights @ norm.pdf(velocity, height*rates, math.sqrt(velocity_variance)))/math.sqrt(math.pi)
    exact_density = norm.pdf(velocity, height*gain*gyro, math.sqrt(velocity_variance+height*height*variance))
    assert abs(integrated_density-exact_density)/exact_density < 1e-12

    gyros, velocities = np.array([-.3, .1, .6]), np.array([.5, -.1, .2])
    stats = sufficient_statistics(gyros, velocities)
    direct = np.sum(norm.logpdf(velocities, height*gain*gyros, math.sqrt(velocity_variance+height*height*variance)))
    reduced = float(log_likelihood(np.array(height), stats, gain, variance, velocity_variance))
    assert abs(direct-(reduced-.5*len(gyros)*math.log(2*math.pi))) < 1e-12

    def expected_log_likelihood(value):
        observation_variance = velocity_variance+value*value*variance
        expected_squared_residual = velocity_variance+value*value*gain*gain*gyro_variance
        return -.5*(math.log(observation_variance)+expected_squared_residual/observation_variance)
    epsilon = 1e-5
    finite_difference = (expected_log_likelihood(height+epsilon)-expected_log_likelihood(height-epsilon))/(2*epsilon)
    analytic = quiet_expected_score(height, gain, variance, gyro_variance, velocity_variance, 1)
    assert analytic < 0 and abs(finite_difference-analytic) < 1e-9
    return {"correct_zero_prior_retained": True,
            "conditional_density_independent_gauss_hermite_check": True,
            "sufficient_statistics_match_direct_likelihood": True,
            "quiet_expected_score_matches_finite_difference": True}


def case_definitions(settings):
    result = []
    for ratio in settings["assumed_rate_to_gyro_sigma_ratios"]:
        result.extend([
            {"name": f"matched_rate_prior_{ratio:g}", "truth_motion": "matched_iid_gaussian",
             "assumed_rate_to_gyro_sigma_ratio": ratio},
            {"name": f"zero_motion_wrong_prior_{ratio:g}", "truth_motion": "fixed_zero",
             "assumed_rate_to_gyro_sigma_ratio": ratio},
        ])
    result.append({"name": "zero_motion_correct_zero_prior", "truth_motion": "fixed_zero",
                   "assumed_rate_to_gyro_sigma_ratio": 0.0})
    return result


def trial_records(seed, settings, cases, integration_grids):
    streams = {name: seed ^ salt for name, salt in settings["stream_xor_salts"].items()}
    generators = {name: np.random.Generator(np.random.PCG64(value)) for name, value in streams.items()}
    height = float(generators["height_prior"].normal(settings["height_prior_mean_m"], settings["height_prior_sigma_m"]))
    count = settings["epochs"]
    rate_standard = generators["physical_rate"].standard_normal(count)
    gyro_sigma = math.sqrt(settings["gyro_intensity_rad2_s"]/settings["aperture_s"])
    gyro_noise = gyro_sigma*generators["gyro_noise"].standard_normal(count)
    velocity_noise = settings["velocity_sigma_mps"]*generators["velocity_noise"].standard_normal(count)
    initial_error = height-settings["height_prior_mean_m"]
    for case in cases:
        assumed_sigma = case["assumed_rate_to_gyro_sigma_ratio"]*gyro_sigma
        rate = assumed_sigma*rate_standard if case["truth_motion"] == "matched_iid_gaussian" else np.zeros(count)
        statistics = sufficient_statistics(rate+gyro_noise, height*rate+velocity_noise)
        record = {
            "seed": seed, "streams": streams, **case,
            "height_truth_m": height, "initial_error_m": initial_error,
            "assumed_rate_sigma_rad_s": assumed_sigma,
            "sufficient_statistics": statistics,
        }
        try:
            posterior, checks, coarse, fine = quadrature(statistics, assumed_sigma, settings, integration_grids)
            error = height-posterior["mean_m"]
            covered = posterior["equal_tailed95_m"][0] <= height <= posterior["equal_tailed95_m"][1]
            record.update({
                "completed": True, "failure": None, "posterior": posterior,
                "final_error_m": error,
                "induced_error_m": settings["height_prior_mean_m"]-posterior["mean_m"],
                "equal_tailed95_covered": bool(covered),
                "numerical_checks": checks,
                "coarse_fine_coverage_flip": bool(
                    (coarse["equal_tailed95_m"][0] <= height <= coarse["equal_tailed95_m"][1])
                    != (fine["equal_tailed95_m"][0] <= height <= fine["equal_tailed95_m"][1])),
                "base_extended_coverage_flip": bool(
                    (fine["equal_tailed95_m"][0] <= height <= fine["equal_tailed95_m"][1]) != covered),
            })
        except Exception as error:
            record.update({"completed": False, "failure": f"{type(error).__name__}: {error}"})
        yield record


def summarize_case(case, records, settings):
    valid = [record for record in records if record["completed"]]
    numerical_failures = [{"seed": record["seed"], "checks": record["numerical_checks"]}
                          for record in valid if not record["numerical_checks"]["passed"]]
    complete = len(valid) == settings["runs"] and not numerical_failures
    result = {**case, "requested_runs": settings["runs"], "completed_runs": len(valid),
              "complete_and_numerically_resolved_population": complete,
              "failures": [{"seed": record["seed"], "reason": record["failure"]}
                           for record in records if not record["completed"]],
              "numerical_failures": numerical_failures,
              "statistical_scope": "Pointwise across independent seeds; paired cases are not additional independent replicates."}
    if not valid:
        return result
    errors = np.array([record["final_error_m"] for record in valid])
    variances = np.array([record["posterior"]["variance_m2"] for record in valid])
    initial = np.array([record["initial_error_m"] for record in valid])
    result.update({
        "mean_final_error_m": mean_interval(errors),
        "mean_induced_error_m": mean_interval([record["induced_error_m"] for record in valid]),
        "actual_rms_error_m": float(np.sqrt(np.mean(errors**2))),
        "centered_rms_error_m": float(np.std(errors)),
        "posterior_rms_sigma_m": float(np.sqrt(np.mean(variances))),
        "initial_rms_error_m": float(np.sqrt(np.mean(initial**2))),
        "mean_normalized_squared_error": float(np.mean(errors**2/variances)),
        "mean_posterior_variance_over_prior": float(np.mean(variances)/settings["height_prior_sigma_m"]**2),
        "equal_tailed95_coverage": coverage_interval(sum(record["equal_tailed95_covered"] for record in valid), len(valid)),
        "prior95_coverage": coverage_interval(int(np.count_nonzero(abs(initial) <= norm.ppf(.975)*settings["height_prior_sigma_m"])), len(valid)),
        "maximum_numerical_differences": {
            key: max(record["numerical_checks"]["differences"][key] for record in valid)
            for key in settings["numerical_gates"]},
        "coarse_fine_coverage_flips": sum(record["coarse_fine_coverage_flip"] for record in valid),
        "base_extended_coverage_flips": sum(record["base_extended_coverage_flip"] for record in valid),
    })
    if not complete:
        result["mean_final_error_m"]["interval95"] = None
        result["mean_induced_error_m"]["interval95"] = None
        result["equal_tailed95_coverage"]["wilson95"] = None
        result["prior95_coverage"]["wilson95"] = None
    return result


def paired_comparisons(grouped, settings):
    result = []
    control = {record["seed"]: record for record in grouped["zero_motion_correct_zero_prior"]}
    for ratio in settings["assumed_rate_to_gyro_sigma_ratios"]:
        wrong = {record["seed"]: record for record in grouped[f"zero_motion_wrong_prior_{ratio:g}"]}
        matched = {record["seed"]: record for record in grouped[f"matched_rate_prior_{ratio:g}"]}
        for reference_name, reference in (("correct_zero_prior", control), ("matched_motion", matched)):
            seeds = sorted(set(wrong) & set(reference))
            valid = [seed for seed in seeds if wrong[seed]["completed"] and reference[seed]["completed"]]
            complete = (len(valid) == settings["runs"]
                        and all(wrong[seed]["numerical_checks"]["passed"]
                                and reference[seed]["numerical_checks"]["passed"] for seed in valid))
            mean_change = mean_interval([wrong[seed]["induced_error_m"]-reference[seed]["induced_error_m"] for seed in valid]) if valid else None
            if mean_change is not None and not complete:
                mean_change["interval95"] = None
            result.append({
                "wrong_prior_ratio": ratio, "reference": reference_name,
                "paired_runs": len(valid), "complete_population": complete,
                "wrong_minus_reference_induced_error_m": mean_change,
            })
    return result


def interpretation(summary):
    lines = [
        "# Exact rate/height likelihood check", "",
        "This calculation integrates the scalar height posterior after analytically marginalizing each independent latent rate. It contains no EKF or nonlinear state reset. Height is sampled from the declared Gaussian prior, with independent prior, physical-rate, gyro-noise and velocity-noise streams. Cases share their corresponding standard-normal draws to permit paired comparisons.", "",
        "For assumed rate variance S and gyro variance Rg, K=S/(S+Rg), Pr=S*Rg/(S+Rg), and v|g,h is Gaussian with mean h*K*g and variance V(h)=Rv+h²*Pr. The exact likelihood uses all1200 epochs through sum(v²), sum(g*v) and sum(g²). Numerical quadrature and range checks are retained for every seed.", "",
        "When physical rate is exactly zero, g and v are independent sensor noise. The expected conditional log-likelihood score is", "",
        "```math", "E[d log L(h)/dh] = -N h [K² Rg Rv + h² Pr²] / [Rv + h² Pr]².", "```", "",
        "It is negative for positive h whenever the assumed rate prior variance is positive. Thus the exact likelihood can favor a smaller positive height when the physical motion prior is wrong. If the correct rate prior is zero, K=Pr=0 and velocity supplies no height information: the posterior remains the height prior.", "",
        "Positive induced error below means that the posterior mean height decreased from its prior mean. Error is truth minus estimate. Intervals are pointwise across independent seeds; cases reuse seeds and are not additional independent replicates.", "",
        "| Physical motion / assumed rate-to-gyro sigma ratio | Mean induced error (m), 95% interval | Actual RMS (m) | Posterior RMS sigma (m) | Equal-tailed95 coverage |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for case in summary["cases"]:
        if "mean_induced_error_m" not in case:
            lines.append(f"| {case['name']} | no valid posterior | — | — | — |")
            continue
        change = case["mean_induced_error_m"]
        interval = change["interval95"]
        formatted = f"{change['mean']:.7f} [{interval[0]:.7f}, {interval[1]:.7f}]" if interval else f"{change['mean']:.7f}; unresolved population"
        coverage = case["equal_tailed95_coverage"]
        lines.append(f"| {case['truth_motion']} / {case['assumed_rate_to_gyro_sigma_ratio']:g} | {formatted} | {case['actual_rms_error_m']:.6f} | {case['posterior_rms_sigma_m']:.6f} | {coverage['covered']}/{coverage['count']} ({100*coverage['probability']:.2f}%) |")
    lines.extend(["", f"Numerically resolved complete populations: {sum(case['complete_and_numerically_resolved_population'] for case in summary['cases'])}/{len(summary['cases'])}.", "",
        "This isolates a mechanism, not the magnitude of any full-navigation result. Independent latent rates are not a temporal white-jerk process, and these experiments have no attitude, mounting, bias, clock, navigation propagation or cross-covariance. A temporal joint model must be tested separately. Exact inference under an assumed model does not ensure calibration under a different physical motion population. The matched controls and correct-zero-prior control are retained alongside the deliberately mismatched cases; no parameter was retuned from these outcomes.", ""])
    return "\n".join(lines)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_bytes()
    cases = case_definitions(SETTINGS)
    protocol = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_before_study_draws": True,
        "settings": SETTINGS, "cases": cases,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "primary_question": "Can false height learning persist under the exact conditional likelihood when the assumed independent transverse-rate prior is nonzero but physical rate is identically zero?",
        "initial_and_physical_priors": "Height is N(1.4,0.2²), independent of all rates and sensor noise. Matched rates are independent across1200 epochs and have the assumed variance. Quiet rates are exactlyzero.",
        "pairing": "Each seed reuses height, standard-normal motion and gyro/velocity noises across cases. Four streams remain independent. Correct-zero control is reported once, since it is identical across nonzero-ratio comparisons.",
        "posterior": "Analytic Gaussian marginalization of latent rates, followed by scalar height quadrature. Report extended18-prior-sigma fine grid; check12-sigma coarse/fine and range extension without adapting settings to results.",
        "failure_policy": "Retain every requested seed, numerical failure and partial result. Suppress inferential intervals for incomplete or numerically unresolved populations; never silently drop them or change grid thresholds.",
        "scope": "Independent-rate scalar diagnostic only; not equivalent to the temporal white-jerk navigation candidate and not a quantitative explanation of its bias.",
    }
    write_new(output/"protocol.json", protocol)
    with (output/"source.py").open("xb") as handle:
        handle.write(source)
    checks = self_test()
    integration_grids = grids(SETTINGS)
    grouped = {case["name"]: [] for case in cases}
    with (output/"per_seed.jsonl").open("x") as handle:
        for seed in range(SETTINGS["first_seed"], SETTINGS["first_seed"]+SETTINGS["runs"]):
            for record in trial_records(seed, SETTINGS, cases, integration_grids):
                grouped[record["name"]].append(record)
                handle.write(json.dumps(record, allow_nan=False, separators=(",", ":"))+"\n")
    summaries = [summarize_case(case, grouped[case["name"]], SETTINGS) for case in cases]
    gyro_variance = SETTINGS["gyro_intensity_rad2_s"]/SETTINGS["aperture_s"]
    for case in summaries:
        gain, variance = conditional_rate(case["assumed_rate_to_gyro_sigma_ratio"]*math.sqrt(gyro_variance), gyro_variance)
        case["quiet_expected_log_likelihood_score_at_prior_mean_per_m"] = quiet_expected_score(
            SETTINGS["height_prior_mean_m"], gain, variance, gyro_variance,
            SETTINGS["velocity_sigma_mps"]**2, SETTINGS["epochs"])
    summary = {
        "schema_version": 1, "protocol_sha256": sha256(output/"protocol.json"),
        "source_sha256": sha256(output/"source.py"), "per_seed_sha256": sha256(output/"per_seed.jsonl"),
        "settings": SETTINGS, "self_tests": checks, "cases": summaries,
        "paired_comparisons": paired_comparisons(grouped, SETTINGS),
        "scope": "Independent seeds, pointwise intervals; equal-tailed posterior coverage. Fixed-zero wrong-prior cases intentionally violate the assumed motion population. No EKF approximation is used.",
    }
    write_new(output/"summary.json", summary)
    with (output/"interpretation.md").open("x") as handle:
        handle.write(interpretation(summary))
    write_new(output/"files.json", {path.name: sha256(path) for path in sorted(output.iterdir()) if path.is_file()})
    print(json.dumps({"output": str(output), "numerically_resolved_cases": sum(case["complete_and_numerically_resolved_population"] for case in summaries),
                      "cases": len(summaries), "records": sum(len(records) for records in grouped.values())}, indent=2))
    if not all(case["complete_and_numerically_resolved_population"] for case in summaries):
        raise SystemExit("One or more complete-population/numerical gates failed; all evidence was retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh directory; fixed protocol settings are not tuned through CLI flags")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    if args.output is not None:
        run(args.output)
    elif not args.self_test:
        parser.error("Provide --output or --self-test")


if __name__ == "__main__":
    main()
