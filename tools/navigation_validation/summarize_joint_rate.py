#!/usr/bin/env python3
"""Summarize paired joint-rate experiment reports without changing raw evidence.

Example: python tools/navigation_validation/summarize_joint_rate.py \
    --root target/joint-rate-study --output target/joint-rate-study/analysis

Each immediate child directory may contain report.json (a campaign) or
case_report.json (one case). Navigation summaries use the final checkpoint;
optional rate and transition diagnostics retain their fixed physical epochs.
Intervals use independent seeds, never pooled trajectory samples. Process exit
codes are retained separately from numerical and statistical run outcomes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm, t as student_t


BOOTSTRAP_REPLICATES = 10_000
POPULATION_METADATA = (
    "known_prior_std", "truth_mount_rpy_deg", "truth_initial_accelerometer_bias_sensor",
    "truth_initial_gyro_bias_sensor", "truth_clock_and_lengths", "truth_nominal_imu_white_intensity",
    "gnss_hz",
)
UNITS = {
    "position_ecef": "m", "velocity_ecef": "m/s", "sensor_attitude_ecef": "rad",
    "accelerometer_correction_sensor": "m/s^2", "gyro_correction_sensor": "rad/s",
    "sensor_to_car_mount_car": "rad", "gnss_time_offset": "s", "antenna_height": "m",
    "rear_axle_distance": "m", "car_attitude_fixed_ned": "rad",
}
SCOPE = ("Pointwise experiment summaries over independent seeds. Paired methods and time "
         "samples are not independent replications. A small discovery population does not "
         "qualify a production filter. Incomplete populations have descriptive height values "
         "only; height contrast intervals and acceptance assessments are suppressed. Copied "
         "report coverage/NEES references describe the recorded successful scoring population.")


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_interval(values, infer):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"mean": None, "interval95": None}
    mean, interval = float(values.mean()), None
    if infer and len(values) >= 2:
        radius = float(student_t.ppf(.975, len(values)-1)
                       * values.std(ddof=1) / math.sqrt(len(values)))
        interval = [mean-radius, mean+radius]
    return {"mean": mean, "interval95": interval}


def tolerance_assessment(interval, bounds):
    if interval is None:
        return "not_assessed_incomplete_population"
    low, high = interval
    if bounds[0] <= low and high <= bounds[1]:
        return "within_tolerance"
    if high < bounds[0] or low > bounds[1]:
        return "outside_tolerance"
    return "inconclusive"


def mse_ratio(after, before, seeds, scenario, infer):
    """Ratio of population MSEs, resampling paired trial indices."""
    after, before = np.asarray(after, dtype=float), np.asarray(before, dtype=float)
    result = {"ratio": None, "paired_bootstrap_interval95": None,
              "bootstrap_replicates": 0, "invalid_bootstrap_replicates": 0}
    if len(before) == 0 or float(np.mean(before**2)) == 0:
        return result
    result["ratio"] = float(np.mean(after**2) / np.mean(before**2))
    if infer and len(before) >= 2:
        key = json.dumps([scenario, list(map(int, seeds))], separators=(",", ":"))
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        indices = np.random.default_rng(seed).integers(
            len(before), size=(BOOTSTRAP_REPLICATES, len(before)))
        denominator = np.mean(before[indices]**2, axis=1)
        result["bootstrap_replicates"] = BOOTSTRAP_REPLICATES
        result["invalid_bootstrap_replicates"] = int(np.count_nonzero(denominator == 0))
        if not result["invalid_bootstrap_replicates"]:
            ratios = np.mean(after[indices]**2, axis=1) / denominator
            result["paired_bootstrap_interval95"] = np.quantile(ratios, [.025, .975]).tolist()
    return result


def centered_rms(mean, rms):
    if mean is None or rms is None:
        return None
    variance = rms*rms-mean*mean
    if variance < -1e-12*max(rms*rms, mean*mean, 1.):
        raise ValueError("Reported mean error exceeds RMS error")
    return math.sqrt(max(variance, 0.))


def endpoint_population(case, settings):
    """Account for every requested seed before computing inference."""
    requested = case["requested_runs"]
    expected = (set(range(settings["first_seed"], settings["first_seed"]+requested))
                if "first_seed" in settings else None)
    records, issues, valid = {}, [], {}
    for record in case.get("height_learning", []):
        seed = record["seed"]
        if seed in records:
            raise ValueError(f"Duplicate height endpoint seed {seed}")
        records[seed] = record
    for seed, record in records.items():
        initial, final = record.get("initial"), record.get("final_state")
        if not record.get("completed") or initial is None or final is None:
            issues.append({"seed": seed, "reason": "incomplete height endpoints"})
            continue
        values = [e.get(k) for e in (initial, final) for k in ("error_m", "variance_m2", "epoch_s")]
        if (any(v is None or not math.isfinite(v) for v in values)
                or initial["variance_m2"] < 0 or final["variance_m2"] < 0):
            issues.append({"seed": seed, "reason": "invalid height endpoint value"})
            continue
        if not math.isclose(final["epoch_s"], case["duration_s"], rel_tol=0., abs_tol=1e-9):
            issues.append({"seed": seed, "reason": "final endpoint is not the requested epoch"})
            continue
        valid[seed] = record
    missing = sorted(expected-set(records)) if expected is not None else []
    unexpected = sorted(set(records)-expected) if expected is not None else []
    complete = (len(records) == requested == len(valid) == case["completed_runs"]
                and not case.get("failures") and not missing and not unexpected)
    return valid, {"requested": requested, "records": len(records), "valid_endpoints": len(valid),
                   "missing_seeds": missing, "unexpected_seeds": unexpected,
                   "invalid_or_incomplete": issues, "complete": complete}


def coordinate_row(common, coordinate):
    row = dict(common, coordinate=coordinate["coordinate"], group=coordinate["group"],
               component=coordinate["component"], units=UNITS.get(coordinate["group"], "see report"),
               mean_error=coordinate["mean_error"], rmse=coordinate["rmse"],
               centered_rms=centered_rms(coordinate["mean_error"], coordinate["rmse"]),
               predicted_rms_sigma=coordinate["predicted_rms_uncertainty"],
               coordinate_nees=coordinate["mean_squared_normalized_error"],
               coverage95_report_assessment=coordinate["coverage_95_assessment"])
    for label in (68, 95, 99):
        coverage = coordinate[f"coverage_{label}"]
        row[f"coverage{label}"] = coverage["observed_probability"]
        if label == 95:
            interval = coverage.get("wilson_95_pointwise") or {}
            row.update(coverage95_lower=interval.get("lower"), coverage95_upper=interval.get("upper"))
    return row


def group_row(common, block, coordinates):
    row = dict(common, group=block["group"], dimensions=block["dimensions"],
               units=UNITS.get(block["group"], "mixed; NEES only"),
               mean_nees=block["mean_nees"], nees_per_dimension=block["normalized_mean_nees"],
               nees_reference_95=block.get("normalized_mean_95_reference"),
               nees_reference_computation_failed=block.get("reference_interval_computation_failed"))
    # A norm across unlike state units has no physical interpretation.
    if block["group"] != "full_state" and len(coordinates) == block["dimensions"]:
        for name, key in (("error_norm_rms", "rmse"), ("predicted_error_norm_rms", "predicted_rms_uncertainty"),
                          ("mean_error_norm", "mean_error")):
            values = [c[key] for c in coordinates]
            row[name] = math.sqrt(sum(x*x for x in values)) if all(x is not None for x in values) else None
        row["centered_error_norm_rms"] = centered_rms(row["mean_error_norm"], row["error_norm_rms"])
        coverages = [c["coverage_95"]["observed_probability"] for c in coordinates]
        finite = [x for x in coverages if x is not None]
        row["marginal_coverage95_min"] = min(finite) if finite else None
        row["marginal_coverage95_max"] = max(finite) if finite else None
        row["marginal_coverage_assessments"] = [c["coverage_95_assessment"] for c in coordinates]
    return row


def process_receipt(directory, all_cases_complete):
    execution = read_json(directory/"execution.json") if (directory/"execution.json").exists() else {}
    command = read_json(directory/"command.json") if (directory/"command.json").exists() else {}
    log_path = next((directory/n for n in ("console.log", "run.log") if (directory/n).exists()), None)
    log = log_path.read_text(errors="replace") if log_path else ""
    exit_code = execution.get("exit_code")
    gui_error = next((line for line in reversed(log.splitlines())
                      if "eframe error" in line and "DISPLAY" in line), None)
    if exit_code == 0:
        classification = "process_exited_successfully"
    elif exit_code is None:
        classification = "exit_status_not_recorded"
    elif gui_error and "Report:" in log:
        classification = "post_report_gui_launch_failure"
    else:
        classification = "nonzero_process_exit_cause_not_inferred"
    return {"classification": classification, "all_case_runs_complete": all_cases_complete,
            "execution": execution, "command_receipt": command,
            "observed_gui_error": gui_error, "console_path": str(log_path) if log_path else None}


def height_intervals(label, case, settings, tolerance):
    """Use paired seeds within each interval, even if a run failed later."""
    if (case["scenario"] != "rate_transitions"
            or not any("checkpoints" in r for r in case.get("height_learning", []))):
        return []
    expected = (set(range(settings["first_seed"], settings["first_seed"]+case["requested_runs"]))
                if "first_seed" in settings else None)
    traces = {}
    for record in case["height_learning"]:
        seed = record["seed"]
        if seed in traces:
            raise ValueError(f"Duplicate height trace seed {seed}")
        trace = {}
        for point in [record.get("initial"), *record.get("checkpoints", []), record.get("final_state")]:
            if point is None:
                continue
            time = point["epoch_s"]
            if time in trace and trace[time] != point:
                raise ValueError(f"Inconsistent repeated height checkpoint for seed {seed} at {time}")
            trace[time] = point
        traces[seed] = trace
    output = []
    for start, end in ((120., 150.), (150., 450.), (450., 480.), (480., 600.)):
        valid, invalid = {}, []
        for seed, trace in traces.items():
            points = [trace.get(start), trace.get(end)]
            if any(p is None or not all(p.get(k) is not None and math.isfinite(p[k])
                                       for k in ("error_m", "variance_m2"))
                   or p["variance_m2"] < 0 for p in points):
                invalid.append(seed)
            else:
                valid[seed] = points
        seeds = sorted(valid)
        missing = sorted(expected-set(valid)) if expected is not None else invalid
        unexpected = sorted(set(traces)-expected) if expected is not None else []
        infer = (len(valid) == case["requested_runs"] and not missing and not unexpected
                 and case["timing_rejections"] == 0)
        before = np.array([valid[s][0]["error_m"] for s in seeds])
        after = np.array([valid[s][1]["error_m"] for s in seeds])
        change = mean_interval(after-before, infer)
        output.append({"campaign": label, "scenario": case["scenario"], "start_s": start, "end_s": end,
                       "requested_runs": case["requested_runs"], "paired_runs": len(seeds),
                       "missing_or_invalid_seeds": missing, "unexpected_seeds": unexpected,
                       "complete_interval_population": infer, "case_completed_runs": case["completed_runs"],
                       "timing_rejections": case["timing_rejections"], "height_error_change_m": change,
                       "end_mse_over_start_mse": mse_ratio(after, before, seeds,
                           f"{case['scenario']}:{start}:{end}", infer),
                       "start_predicted_rms_sigma_m": math.sqrt(np.mean([valid[s][0]["variance_m2"] for s in seeds])) if seeds else None,
                       "end_predicted_rms_sigma_m": math.sqrt(np.mean([valid[s][1]["variance_m2"] for s in seeds])) if seeds else None,
                       "quiet_interval": start == 480.,
                       "quiet_induced_mean_assessment": tolerance_assessment(change["interval95"], tolerance)
                       if start == 480. else "learning_interval_not_a_zero_drift_test"})
    return output


def coverage_result(errors, sigmas, probability, infer):
    z = float(norm.ppf((1+probability)/2))
    n = len(errors)
    count = int(np.count_nonzero(np.abs(errors) <= z*sigmas))
    result = {"nominal_probability": probability, "valid_runs": n, "covered_runs": count,
              "observed_probability": count/n if n else None, "wilson_95_pointwise": None,
              "assessment": "not_assessed_incomplete_population"}
    if infer and n:
        p, critical = count/n, float(norm.ppf(.975))
        denominator = 1+critical**2/n
        center = (p+critical**2/(2*n))/denominator
        radius = critical*math.sqrt(p*(1-p)/n+critical**2/(4*n*n))/denominator
        low, high = center-radius, center+radius
        result["wilson_95_pointwise"] = {"lower": low, "upper": high}
        if probability == .95:
            result["assessment"] = ("pass" if .92 <= low and high <= .98 else
                                    "fail" if high < .92 or low > .98 else "inconclusive")
        else:
            result["assessment"] = "no_engineering_range_for_this_probability"
    return result


def rate_checkpoints(label, case, settings):
    """Score the reported corrected inertial aperture mean, not a raw rate."""
    records = case.get("joint_rate_checkpoints", [])
    if not records and ("joint_rate_checkpoints" not in case or settings.get("joint_rate_density") is None):
        return []
    by_time = {}
    for record in records:
        by_time.setdefault(record["epoch_s"], []).append(record)
    for checkpoint in case["checkpoints"]:
        if checkpoint["epoch_s"] > 0:
            by_time.setdefault(checkpoint["epoch_s"], [])
    expected = (set(range(settings["first_seed"], settings["first_seed"]+case["requested_runs"]))
                if "first_seed" in settings else None)
    output = []
    for time, samples in sorted(by_time.items()):
        valid, failures, duplicate, seen = {}, [], set(), set()
        for record in samples:
            seed = record["seed"]
            if seed in seen:
                duplicate.add(seed)
                valid.pop(seed, None)
                continue
            seen.add(seed)
            try:
                error = np.asarray(record["error_rad_s"], dtype=float)
                covariance = np.asarray(record["covariance_rad2_s2"], dtype=float)
                if error.shape != (3,) or covariance.shape != (3, 3):
                    raise ValueError("incorrect rate error/covariance shape")
                if not np.all(np.isfinite(error)) or not np.all(np.isfinite(covariance)):
                    raise ValueError("non-finite rate error/covariance")
                diagonal = np.diag(covariance)
                if np.any(diagonal <= 0):
                    raise ValueError("non-positive rate variance")
                asymmetry = float(np.max(np.abs(covariance-covariance.T)
                                        / np.sqrt(diagonal[:, None]*diagonal[None, :])))
                if asymmetry > 1e-6:
                    raise ValueError("asymmetric rate covariance")
                symmetric = .5*(covariance+covariance.T)
                whitened = np.linalg.solve(np.linalg.cholesky(symmetric), error)
                nees = float(whitened @ whitened)
                if not math.isfinite(nees):
                    raise ValueError("non-finite rate NEES")
                valid[seed] = (error, diagonal, nees, asymmetry)
            except (KeyError, ValueError, np.linalg.LinAlgError) as failure:
                failures.append({"seed": seed, "reason": str(failure)})
        missing = sorted(expected-set(valid)) if expected is not None else []
        unexpected = sorted(seen-expected) if expected is not None else []
        infer = (len(valid) == case["requested_runs"] and not failures and not duplicate
                 and not missing and not unexpected and case["timing_rejections"] == 0)
        seeds = sorted(valid)
        errors = np.array([valid[s][0] for s in seeds]).reshape(-1, 3)
        variances = np.array([valid[s][1] for s in seeds]).reshape(-1, 3)
        nees = np.array([valid[s][2] for s in seeds])
        components = []
        for axis in range(3):
            error, variance = errors[:, axis], variances[:, axis]
            components.append({"component": axis, "mean_error_rad_s": mean_interval(error, infer),
                               "rmse_rad_s": float(np.sqrt(np.mean(error**2))) if seeds else None,
                               "centered_rms_rad_s": float(np.std(error)) if seeds else None,
                               "predicted_rms_sigma_rad_s": float(np.sqrt(np.mean(variance))) if seeds else None,
                               "mean_squared_normalized_error": float(np.mean(error**2/variance)) if seeds else None,
                               "coverage_68": coverage_result(error, np.sqrt(variance), .6826894921370859, infer),
                               "coverage_95": coverage_result(error, np.sqrt(variance), .95, infer),
                               "coverage_99": coverage_result(error, np.sqrt(variance), .99, infer)})
        reference = (dict(zip(("lower", "upper"),
                             (chi2.ppf([.025, .975], 3*len(seeds))/(3*len(seeds))).tolist()))
                     if infer and seeds else None)
        output.append({"campaign": label, "scenario": case["scenario"], "epoch_s": time,
                       "rate_density_rad2_s3": settings.get("joint_rate_density"),
                       "coordinate": "corrected inertial angular rate in sensor axes; physical aperture mean",
                       "covariance_contract": "P_uu + P_bb + P_ub + P_bu; block only, not augmented-state NEES",
                       "requested_runs": case["requested_runs"], "recorded_samples": len(samples),
                       "valid_runs": len(seeds), "missing_or_invalid_seeds": missing,
                       "unexpected_seeds": unexpected, "duplicate_seeds": sorted(duplicate),
                       "failures": failures, "complete_checkpoint_population": infer,
                       "case_completed_runs": case["completed_runs"], "timing_rejections": case["timing_rejections"],
                       "symmetrized_samples": sum(valid[s][3] > 0 for s in seeds),
                       "max_normalized_asymmetry": max((valid[s][3] for s in seeds), default=None),
                       "mean_nees": float(nees.mean()) if seeds else None,
                       "nees_per_dimension": float(nees.mean()/3) if seeds else None,
                       "normalized_nees_95_gaussian_reference": reference, "components": components})
    return output


def joint_nees_checkpoints(label, case, settings):
    """Summarize the separately computed full 24-state quadratic forms."""
    records = case.get("joint_rate_checkpoints", [])
    if not any("joint_nees" in r for r in records):
        return []
    by_time = {c["epoch_s"]: [] for c in case["checkpoints"] if c["epoch_s"] > 0}
    for record in records:
        by_time.setdefault(record["epoch_s"], []).append(record)
    expected = (set(range(settings["first_seed"], settings["first_seed"]+case["requested_runs"]))
                if "first_seed" in settings else None)
    output = []
    for time, samples in sorted(by_time.items()):
        valid, seen, duplicate, failures = {}, set(), set(), []
        for record in samples:
            seed = record["seed"]
            if seed in seen:
                duplicate.add(seed)
                valid.pop(seed, None)
                continue
            seen.add(seed)
            value = record.get("joint_nees")
            if value is None or not math.isfinite(value) or value < 0:
                failures.append({"seed": seed, "reason": "missing, non-finite or negative joint NEES"})
            else:
                valid[seed] = value
        missing = sorted(expected-set(valid)) if expected is not None else []
        unexpected = sorted(seen-expected) if expected is not None else []
        infer = (len(valid) == case["requested_runs"] and not missing and not unexpected
                 and not duplicate and not failures and case["timing_rejections"] == 0)
        values = np.array([valid[s] for s in sorted(valid)], dtype=float)
        reference = (dict(zip(("lower", "upper"),
                             (chi2.ppf([.025, .975], 24*len(values))/(24*len(values))).tolist()))
                     if infer and len(values) else None)
        output.append({"campaign": label, "scenario": case["scenario"], "epoch_s": time,
                       "rate_density_rad2_s3": settings.get("joint_rate_density"), "dimensions": 24,
                       "quadratic_form_source": "Reported full navigation/raw-rate quadratic form, including cross blocks; equivalent under the invertible corrected-rate transform; no jitter",
                       "requested_runs": case["requested_runs"], "recorded_samples": len(samples),
                       "valid_runs": len(values), "missing_or_invalid_seeds": missing,
                       "unexpected_seeds": unexpected, "duplicate_seeds": sorted(duplicate),
                       "failures": failures, "case_failure_count": len(case.get("failures", [])),
                       "complete_checkpoint_population": infer, "case_completed_runs": case["completed_runs"],
                       "timing_rejections": case["timing_rejections"],
                       "mean_nees": float(values.mean()) if len(values) else None,
                       "nees_per_dimension": float(values.mean()/24) if len(values) else None,
                       "sample_variance_nees": float(values.var(ddof=1)) if len(values) > 1 else None,
                       "normalized_nees_95_gaussian_reference": reference})
    return output


def summarize_case(label, case, settings, tolerance, population_metadata=None):
    checkpoint = max(case["checkpoints"], key=lambda c: c["epoch_s"])
    state = checkpoint["state"]
    if not math.isclose(checkpoint["epoch_s"], case["duration_s"], rel_tol=0., abs_tol=1e-9):
        raise ValueError("Last checkpoint is not the requested final epoch")
    endpoints, population = endpoint_population(case, settings)
    scoring_complete = (state["valid_runs"] == case["requested_runs"] and state["failed_runs"] == 0
                        and checkpoint["missing_runs"] == 0)
    infer = population["complete"] and scoring_complete and case["timing_rejections"] == 0
    common = dict(campaign=label, scenario=case["scenario"], epoch_s=checkpoint["epoch_s"],
                  rate_density_rad2_s3=settings.get("joint_rate_density"),
                  requested_runs=case["requested_runs"], completed_runs=case["completed_runs"],
                  valid_runs=state["valid_runs"], failed_runs=state["failed_runs"],
                  missing_runs=checkpoint["missing_runs"], timing_rejections=case["timing_rejections"],
                  complete_population=infer)
    coordinates = [coordinate_row(common, c) for c in state["coordinates"]]
    groups = [group_row(common, b, [c for c in state["coordinates"] if c["group"] == b["group"]])
              for b in state["blocks"]]
    groups.append(group_row(common, state["full_state"], []))
    car = checkpoint.get("car_attitude")
    if car:
        car_common = dict(common, valid_runs=car["valid_runs"], failed_runs=car["failed_runs"],
                          missing_runs=checkpoint["car_attitude_missing_runs"],
                          complete_population=infer and car["valid_runs"] == case["requested_runs"]
                          and car["failed_runs"] == 0 and checkpoint["car_attitude_missing_runs"] == 0)
        coordinates.extend(coordinate_row(car_common, c) for c in car["coordinates"])
        groups.append(group_row(car_common, car["nees"], car["coordinates"]))
    seeds = sorted(endpoints)
    initial = np.array([endpoints[s]["initial"]["error_m"] for s in seeds])
    final = np.array([endpoints[s]["final_state"]["error_m"] for s in seeds])
    change = mean_interval(final-initial, infer)
    height = dict(common, endpoint_population=population, statistics_are_descriptive_only=not infer,
                  rate_checkpoint_field_present="joint_rate_checkpoints" in case,
                  joint_nees_field_present=any("joint_nees" in r for r in case.get("joint_rate_checkpoints", [])),
                  height_trace_field_present=any("checkpoints" in r for r in case.get("height_learning", [])),
                  initial_error=mean_interval(initial, infer), final_error=mean_interval(final, infer),
                  induced_error=change,
                  induced_mean_tolerance_m=list(tolerance),
                  induced_mean_tolerance_assessment=tolerance_assessment(change["interval95"], tolerance),
                  initial_rmse_m=float(np.sqrt(np.mean(initial**2))) if len(seeds) else None,
                  final_rmse_m=float(np.sqrt(np.mean(final**2))) if len(seeds) else None,
                  final_centered_rms_m=float(np.std(final)) if len(seeds) else None,
                  final_mse_over_initial_mse=mse_ratio(final, initial, seeds, case["scenario"], infer),
                  failures=case.get("failures", []), covariance_failures=state.get("failures"),
                  final_checkpoint_innovations=checkpoint.get("innovations"),
                  innovations=case.get("innovations"))
    height["reported_height"] = next((c for c in state["coordinates"] if c["group"] == "antenna_height"), None)
    return {"height": height, "coordinates": coordinates, "groups": groups,
            "height_intervals": height_intervals(label, case, settings, tolerance),
            "rate_checkpoints": rate_checkpoints(label, case, settings),
            "joint_nees_checkpoints": joint_nees_checkpoints(label, case, settings),
            "endpoints": endpoints, "settings": settings, "case": case,
            "population_metadata": population_metadata or {}}


def paired_height(candidate, baseline):
    ca, ba = candidate["endpoints"], baseline["endpoints"]
    seeds = sorted(ca.keys() & ba.keys())
    initial_match = all(ca[s]["initial"] == ba[s]["initial"] for s in seeds)
    physical_keys = ("imu_hz", "imu_white_noise_family", "physical_imu_noise_scale", "gnss_phase_s",
                     "duration_s", "roll_pitch_amplitude_scale", "use_gnss_velocity")
    differences = {key: [baseline["settings"].get(key), candidate["settings"].get(key)]
                   for key in physical_keys if baseline["settings"].get(key) != candidate["settings"].get(key)}
    for key in ("effective_truth_imu_white_intensity", "effective_gnss_phase_s"):
        if baseline["case"].get(key) != candidate["case"].get(key):
            differences[key] = [baseline["case"].get(key), candidate["case"].get(key)]
    missing_metadata = [key for key in POPULATION_METADATA
                        if key not in baseline["population_metadata"] or key not in candidate["population_metadata"]]
    metadata_differences = {key: [baseline["population_metadata"].get(key), candidate["population_metadata"].get(key)]
                            for key in POPULATION_METADATA
                            if baseline["population_metadata"].get(key) != candidate["population_metadata"].get(key)}
    a, b = candidate["height"], baseline["height"]
    infer = (a["complete_population"] and b["complete_population"] and set(ca) == set(ba)
             and initial_match and not differences and not missing_metadata and not metadata_differences)
    cf = np.array([ca[s]["final_state"]["error_m"] for s in seeds])
    bf = np.array([ba[s]["final_state"]["error_m"] for s in seeds])
    ci = np.array([ca[s]["initial"]["error_m"] for s in seeds])
    bi = np.array([ba[s]["initial"]["error_m"] for s in seeds])
    return {"campaign": a["campaign"], "baseline": b["campaign"], "scenario": a["scenario"],
            "paired_seeds": len(seeds), "candidate_only_seeds": sorted(set(ca)-set(ba)),
            "baseline_only_seeds": sorted(set(ba)-set(ca)), "initial_endpoints_match": initial_match,
            "physical_setting_differences": differences, "complete_pair_population": infer,
            "population_metadata_differences": metadata_differences,
            "population_metadata_missing": missing_metadata,
            "pairing_scope": "Seed/initial-endpoint/settings checks; not an independent verification of every sensor sample.",
            "candidate_minus_baseline_error_m": mean_interval(cf-bf, infer),
            "candidate_minus_baseline_induced_error_m": mean_interval((cf-ci)-(bf-bi), infer),
            "candidate_minus_baseline_squared_error_m2": mean_interval(cf*cf-bf*bf, infer),
            "candidate_mse_over_baseline_mse": mse_ratio(cf, bf, seeds, a["scenario"], infer)}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["campaign", "scenario"]
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(",", ":"))
                             if isinstance(value, (dict, list)) else value for key, value in row.items()})


def number(value):
    return "unavailable" if value is None else f"{value:.6g}"


def interval_text(value):
    result = number(value["mean"])
    if value["interval95"] is not None:
        result += " [" + ", ".join(number(x) for x in value["interval95"]) + "]"
    return result


def protocol_differences(case, settings, protocol):
    """Keep smoke/other populations visible without calling them the frozen sweep."""
    if not protocol:
        return {"protocol": "not supplied"}
    comparisons = {
        "runs": (case["requested_runs"], protocol.get("runs")),
        "first_seed": (settings.get("first_seed"), protocol.get("seed_first")),
        "duration_s": (case["duration_s"], protocol.get("duration_s")),
        "imu_hz": (settings.get("imu_hz"), protocol.get("imu_hz")),
        "gnss_phase_s": (case.get("effective_gnss_phase_s"), protocol.get("gnss_phase_s")),
        "physical_imu_sigma_scale": (settings.get("physical_imu_noise_scale"), protocol.get("physical_imu_sigma_scale")),
        "assumed_imu_sigma_scale": (settings.get("assumed_imu_noise_scale"), protocol.get("assumed_imu_sigma_scale")),
        "roll_pitch_amplitude_scale": (settings.get("roll_pitch_amplitude_scale"), protocol.get("roll_pitch_amplitude_scale")),
    }
    differences = {name: {"report": actual, "protocol": expected}
                   for name, (actual, expected) in comparisons.items() if actual != expected}
    if case["scenario"] not in protocol.get("cases", []):
        differences["scenario"] = {"report": case["scenario"], "protocol": protocol.get("cases", [])}
    density = settings.get("joint_rate_density")
    if density is not None and density not in protocol.get("candidate_rate_densities_rad2_s3", []):
        differences["joint_rate_density"] = {"report": density,
                                              "protocol": protocol.get("candidate_rate_densities_rad2_s3", [])}
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", default="production-discovery")
    args = parser.parse_args()
    protocol_path = args.root/"protocol.json"
    protocol = read_json(protocol_path) if protocol_path.exists() else {}
    tolerance = protocol.get("criteria", {}).get("height_induced_bias_m", [-.02, .02])
    summaries, sources, missing_reports, input_failures = [], [], [], []
    for directory in sorted(args.root.iterdir()):
        if not directory.is_dir() or directory.resolve() == args.output.resolve():
            continue
        path = next((directory/name for name in ("report.json", "case_report.json")
                     if (directory/name).exists()), None)
        if path is None:
            if any((directory/name).exists() for name in ("command.json", "execution.json")):
                missing_reports.append(str(directory))
            continue
        try:
            report = read_json(path)
            cases = report.get("cases", [report] if "scenario" in report else [])
            if not cases:
                raise ValueError("Report has no cases")
            settings = report.get("settings", {})
            metadata = {key: report[key] for key in POPULATION_METADATA if key in report}
            parsed = [summarize_case(directory.name, c, settings, tolerance, metadata) for c in cases]
            for item in parsed:
                differences = protocol_differences(item["case"], settings, protocol)
                item["height"]["matches_current_protocol"] = not differences
                item["height"]["protocol_differences"] = differences
                item["height"]["model_contract"] = item["case"].get("model_contract")
                for row in item["coordinates"] + item["groups"]:
                    row["matches_current_protocol"] = not differences
            source = {"campaign": directory.name, "path": str(path), "sha256": sha256(path),
                      "settings": settings, "population_metadata": metadata,
                      "process": process_receipt(directory, all(x["height"]["endpoint_population"]["complete"]
                                                                for x in parsed))}
            summaries.extend(parsed)
            sources.append(source)
        except (KeyError, TypeError, ValueError, OSError) as error:
            input_failures.append({"path": str(path), "reason": str(error)})
    by_key = {(s["height"]["campaign"], s["height"]["scenario"]): s for s in summaries}
    if len(by_key) != len(summaries):
        raise ValueError("Duplicate campaign/scenario records")
    paired = [paired_height(s, by_key[args.baseline, s["height"]["scenario"]])
              for s in summaries if s["height"]["campaign"] != args.baseline
              and (args.baseline, s["height"]["scenario"]) in by_key]
    coordinates = [r for s in summaries for r in s["coordinates"]]
    groups = [r for s in summaries for r in s["groups"]]
    heights = [s["height"] for s in summaries]
    intervals = [r for s in summaries for r in s["height_intervals"]]
    rates = [r for s in summaries for r in s["rate_checkpoints"]]
    joint_scores = [r for s in summaries for r in s["joint_nees_checkpoints"]]
    rate_groups = [{key: value for key, value in r.items() if key != "components"} for r in rates]
    rate_coordinates = [dict(group, **component) for group, r in zip(rate_groups, rates, strict=True)
                        for component in r["components"]]
    observed_densities = {s["settings"].get("joint_rate_density") for s in summaries
                          if s["height"]["matches_current_protocol"]}
    missing_densities = [q for q in protocol.get("candidate_rate_densities_rad2_s3", []) if q not in observed_densities]
    observed_cases = {(s["settings"].get("joint_rate_density"), s["height"]["scenario"]) for s in summaries
                      if s["height"]["matches_current_protocol"]}
    missing_cases = [{"rate_density_rad2_s3": q, "scenario": scenario}
                     for q in protocol.get("candidate_rate_densities_rad2_s3", [])
                     for scenario in protocol.get("cases", []) if (q, scenario) not in observed_cases]
    result = {"schema_version": 1, "stage": protocol.get("stage", "unspecified"),
              "scope": SCOPE, "production_qualification": False,
              "analysis_source_sha256": sha256(Path(__file__)),
              "protocol": protocol, "protocol_sha256": sha256(protocol_path) if protocol_path.exists() else None,
              "sources": sources, "missing_reports": missing_reports, "input_failures": input_failures,
              "baseline_report_present": any(s["campaign"] == args.baseline for s in sources),
              "planned_candidate_densities_without_report": missing_densities,
              "planned_candidate_cases_without_report": missing_cases,
              "height": heights, "paired_height": paired, "coordinates": coordinates, "groups": groups,
              "height_intervals": intervals, "rate_checkpoints": rates,
              "joint_nees_checkpoints": joint_scores}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for name, rows in (("coordinates", coordinates), ("groups", groups), ("height", heights),
                       ("paired-height", paired), ("height-intervals", intervals),
                       ("rate", rate_coordinates), ("rate-nees", rate_groups), ("joint-nees", joint_scores)):
        write_csv(args.output/f"{name}.csv", rows)
    text = [f"# Joint-rate {protocol.get('stage', 'experiment')} summary", "", SCOPE, "",
            "Group RMS values are vector-norm RMS within one physical unit; the full mixed-unit state has NEES only.",
            "Group coverage ranges are marginal-coordinate ranges, not joint coverage.", "",
            "Induced height error is a change from each trial's initial error. During observable motion it includes legitimate prior correction; assess learning with final error and MSE as well as the change.", "",
            "| Campaign | Scenario | Complete / requested | Height induced error [95% CI], m | Height RMS / sigma, m | Height 95% coverage |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for h in [x for x in heights if x["matches_current_protocol"]]:
        coordinate = h["reported_height"] or {}
        coverage = (coordinate.get("coverage_95") or {}).get("observed_probability")
        text.append(f"| {h['campaign']} | {h['scenario']} | {h['completed_runs']} / {h['requested_runs']} | "
                    f"{interval_text(h['induced_error'])} | {number(h['final_rmse_m'])} / "
                    f"{number(coordinate.get('predicted_rms_uncertainty'))} | {number(coverage)} |")
    additional = [h for h in heights if not h["matches_current_protocol"]]
    if additional:
        text.extend(["", "## Additional populations outside the current protocol", "",
                     "These are preserved separately and are not counted as the current frozen study population.", ""])
        for h in additional:
            text.append(f"- {h['campaign']}, {h['scenario']}: {h['completed_runs']}/{h['requested_runs']} completed; "
                        f"differences: {', '.join(h['protocol_differences'])}.")
    if intervals:
        text.extend(["", "## Paired changes within transition intervals", "",
                     "Each interval requires both endpoints from every requested seed. A later failure does not discard an earlier complete interval.", "",
                     "| Campaign | Interval, s | Paired / requested | Height error change [95% CI], m | End / start MSE |",
                     "| --- | ---: | ---: | ---: | ---: |"])
        for row in intervals:
            text.append(f"| {row['campaign']} | {row['start_s']:g}–{row['end_s']:g} | "
                        f"{row['paired_runs']} / {row['requested_runs']} | "
                        f"{interval_text(row['height_error_change_m'])} | "
                        f"{number(row['end_mse_over_start_mse']['ratio'])} |")
    if rates:
        text.extend(["", "## Corrected inertial sensor-rate diagnostics", "",
                     "The rate truth and covariance refer to the same physical aperture mean. Rate NEES uses its full 3×3 marginal covariance. It is not added to navigation NEES to claim a full augmented-state statistic.",
                     "All fixed-epoch component RMS/sigma/coverage and block NEES are in rate.csv, rate-nees.csv and summary.json."])
    if joint_scores:
        text.extend(["", "## Full navigation/rate NEES", "",
                     "joint-nees.csv contains the separately computed full 24-state quadratic form, with all navigation/rate cross covariance. Mean NEES is divided by 24; pointwise Gaussian reference bounds use 24 times the independent-seed count. They are not formed by adding the marginal scores. Missing or invalid joint scores suppress the reference interval."])
    text.extend(["", "## Process receipts", ""])
    for source in sources:
        receipt = source["process"]
        text.append(f"- {source['campaign']}: {receipt['classification']}; process exit "
                    f"{receipt['execution'].get('exit_code', 'unrecorded')}. "
                    f"All case runs complete: {receipt['all_case_runs_complete']}.")
    text.extend(["", f"Missing reports: {len(missing_reports)}. Unreadable/invalid inputs: {len(input_failures)}.",
                 f"Planned candidate densities without a report: {missing_densities}.", "",
                 "Numerical failures, timing rejections, missing endpoints and covariance failures are retained in summary.json.",
                 "Older frozen reports may lack optional rate and transition checkpoints; their absence is not a performance result.",
                 "A nonzero process exit is never interpreted as a covariance or coverage failure from its code alone.", ""])
    (args.output/"summary.md").write_text("\n".join(text))
    print(f"Summarized {len(heights)} case populations from {len(sources)} reports; {len(paired)} paired contrasts.")
    print(args.output/"summary.json")
    if input_failures or not heights:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
