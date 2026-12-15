#!/usr/bin/env python3
"""Frozen paired substep and physical-truth gates.

Reads immediate */report.json matched campaigns. Every requested seed,
checkpoint, density and substep is required. Writes a new immutable JSON
receipt. Numerical-sensitivity qualification is not a covariance theorem.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np

SYMMETRY_ROUNDOFF_LIMIT = 1e-10
PHYSICAL_METADATA = (
    "fixed_nominal_reference", "navigation_prior_std", "initial_physical_rate_sigma_rad_s",
    "initial_acceleration_sigma_rad_s2", "fixed_specific_force_sensor_mps2",
    "imu_white_intensity", "gnss_nominal_std", "gnss_reported_variance", "truth_contract",
)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON constant {value}")
    return json.loads(path.read_text(), parse_constant=reject)

def array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"invalid {name}; expected finite shape {shape}")
    return result

def full_checkpoint(checkpoint):
    nav = array(checkpoint["navigation_covariance"], (21, 21), "navigation covariance")
    motion = array(checkpoint["motion_covariance"], (6, 6), "motion covariance")
    cross = array(checkpoint["navigation_motion_cross_covariance"], (21, 6), "cross covariance")
    covariance = np.block([[nav, cross], [cross.T, motion]])
    error = np.concatenate((array(checkpoint["navigation_error"], (21,), "navigation error"),
                            array(checkpoint["motion_error"], (6,), "motion error")))
    return error, covariance

def scaled_cholesky(covariance):
    diagonal = np.diag(covariance)
    if np.any(diagonal <= 0):
        raise ValueError("non-positive covariance diagonal; no jitter permitted")
    scales = np.sqrt(diagonal)
    normalized = covariance/scales[:, None]/scales[None, :]
    asymmetry = float(np.max(np.abs(normalized-normalized.T)))
    if not math.isfinite(asymmetry) or asymmetry > SYMMETRY_ROUNDOFF_LIMIT:
        raise ValueError(f"normalized covariance asymmetry {asymmetry}")
    symmetric = .5*(normalized+normalized.T)
    return scales, np.linalg.cholesky(symmetric), symmetric, asymmetry

def compare_checkpoint(candidate, reference, gate):
    error, covariance = full_checkpoint(candidate)
    reference_error, reference_covariance = full_checkpoint(reference)
    scales, lower, normalized_reference, ref_asymmetry = scaled_cholesky(reference_covariance)
    candidate_scales, _, normalized_candidate, asymmetry = scaled_cholesky(covariance)
    symmetric_candidate = normalized_candidate*candidate_scales[:, None]*candidate_scales[None, :]
    delta = symmetric_candidate/scales[:, None]/scales[None, :]-normalized_reference
    left_whitened = np.linalg.solve(lower, delta)
    whitened = np.linalg.solve(lower, left_whitened.T).T
    singular_values = np.linalg.svd(whitened, compute_uv=False)
    state_changes = np.abs(error-reference_error)/scales
    if not np.all(np.isfinite(state_changes)) or not np.all(np.isfinite(singular_values)):
        raise ValueError("nonfinite whitened numerical comparison")
    state_max, covariance_max = float(np.max(state_changes)), float(singular_values[0])
    return {
        "state_change_in_reference_sigma": state_changes.tolist(),
        "maximum_state_change_in_reference_sigma": state_max,
        "maximum_state_change_coordinate": int(np.argmax(state_changes)),
        "reference_standard_deviations": scales.tolist(),
        "whitened_covariance_singular_values": singular_values.tolist(),
        "whitened_covariance_change_spectral_norm": covariance_max,
        "candidate_normalized_asymmetry": asymmetry,
        "reference_normalized_asymmetry": ref_asymmetry,
        "state_gate_passed": state_max < gate["maximum_state_change_in_reported_sigma"],
        "covariance_gate_passed": covariance_max < gate["maximum_whitened_covariance_change_spectral_norm"],
    }

def truth_check(trial, protocol):
    gate = protocol["numerical_gate"]
    refinement = trial.get("truth_refinement")
    issues, checks = [], []
    if not isinstance(refinement, dict):
        return {"seed": trial.get("seed"), "passed": False,
                "issues": ["missing truth refinement"], "checks": []}
    fine_hz = protocol["matched"]["truth_hz"]
    expected = {"fine_hz": fine_hz, "coarse_hz": fine_hz//2,
                "compared_epochs": gate["duration_s"]*fine_hz//2,
                "compared_gnss_epochs": gate["duration_s"]*protocol["gnss_hz"],
                "same_physical_endpoint_and_integral_draws": True,
                "shared_exact_aperture_means": True}
    for key, value in expected.items():
        if refinement.get(key) != value:
            issues.append(f"{key}: observed {refinement.get(key)!r}, expected {value!r}")
    thresholds = {
        "max_position_difference_m": gate["truth_refinement_max_position_m"],
        "max_gnss_position_difference_m": gate["truth_refinement_max_position_m"],
        "max_velocity_difference_mps": gate["truth_refinement_max_velocity_mps"],
        "max_gnss_velocity_difference_mps": gate["truth_refinement_max_velocity_mps"],
        "max_rotation_difference_rad": gate["truth_refinement_max_rotation_rad"],
        "max_gnss_acceleration_difference_mps2": gate["truth_refinement_max_gnss_acceleration_mps2"],
    }
    for field, limit in thresholds.items():
        value = refinement.get(field)
        passed = isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value < limit
        checks.append({"field": field, "value": value, "strict_upper_limit": limit, "passed": passed})
        if not passed:
            issues.append(f"truth gate failed: {field}")
    return {"seed": trial["seed"], "passed": not issues, "issues": issues,
            "checks": checks, "reported_refinement": refinement}

def check_report(report, protocol):
    gate, settings = protocol["numerical_gate"], report["settings"]
    expected_seeds = list(range(gate["first_seed"], gate["first_seed"]+gate["runs"]))
    epochs = list(map(float, range(gate["duration_s"]+1)))
    issues, trials, checkpoint_maps = [], {}, {}
    expected_settings = {"runs": gate["runs"], "first_seed": gate["first_seed"],
                         "duration_s": gate["duration_s"], "imu_hz": protocol["imu_hz"],
                         "truth_hz": protocol["matched"]["truth_hz"],
                         "gnss_phase_s": protocol["gnss_physical_phase_s"]}
    for key, value in expected_settings.items():
        if settings.get(key) != value:
            issues.append(f"settings.{key}: observed {settings.get(key)!r}, expected {value!r}")
    for key, value in (("requested_runs", gate["runs"]), ("completed_runs", gate["runs"]),
                       ("failed_runs", 0), ("timing_rejections", 0)):
        if report.get(key) != value:
            issues.append(f"{key}: observed {report.get(key)!r}, expected {value!r}")
    if report.get("expected_checkpoint_epochs_s") != epochs:
        issues.append("declared checkpoint epochs differ from frozen every-second grid")
    for field in PHYSICAL_METADATA:
        if field not in report:
            issues.append(f"missing physical metadata: {field}")
    for field, protocol_field in (
        ("initial_physical_rate_sigma_rad_s", "initial_physical_rate_sigma_rad_s"),
        ("initial_acceleration_sigma_rad_s2", "initial_component_acceleration_sigma_rad_s2"),
    ):
        if report.get(field) != protocol[protocol_field]:
            issues.append(f"{field} differs from protocol")
    intensity = array(report["imu_white_intensity"], (6,), "IMU intensity")
    declared = np.array([protocol["accelerometer_intensity_m2_s3"]]*3
                        +[protocol["gyro_intensity_rad2_s"]]*3)
    # The production density object stores/factors f32. Preserve its recorded
    # actual values, allowing only the declared representation's roundoff here.
    if not np.allclose(intensity, declared, rtol=8*np.finfo(np.float32).eps, atol=0.):
        issues.append("IMU intensity differs from protocol beyond f32 roundoff")
    summaries = []
    for trial in report["trials"]:
        seed = trial["seed"]
        if seed in trials:
            issues.append(f"duplicate seed {seed}")
            continue
        trials[seed] = trial
        outcome = {key: trial.get(key) for key in
                   ("completed", "completed_apertures", "failure", "timing_rejections")}
        local = []
        if trial.get("completed") is not True or trial.get("failure") is not None:
            local.append("trial did not complete successfully")
        if trial.get("timing_rejections") != 0:
            local.append("trial has timing rejections")
        if trial.get("completed_apertures") != gate["duration_s"]*protocol["imu_hz"]:
            local.append("trial aperture population is incomplete")
        mapping = {}
        for checkpoint in trial["checkpoints"]:
            epoch = checkpoint["epoch_s"]
            if epoch in mapping:
                local.append(f"duplicate checkpoint {epoch}")
            mapping[epoch] = checkpoint
        if sorted(mapping) != epochs:
            local.append("trial checkpoint population differs from frozen epochs")
        checkpoint_maps[seed] = mapping
        truth = truth_check(trial, protocol)
        if not truth["passed"]:
            local.append("physical truth refinement gate failed")
        issues.extend(f"seed {seed}: {message}" for message in local)
        summaries.append({"seed": seed, "issues": local, "recorded_outcome": outcome,
                          "checkpoint_epochs_s": sorted(mapping), "truth_refinement": truth})
    if sorted(trials) != expected_seeds:
        issues.append("seed population differs from frozen requested seeds")
    return {"passed": not issues, "issues": issues, "settings": settings,
            "requested_seeds": expected_seeds, "observed_seeds": sorted(trials),
            "expected_epochs_s": epochs, "trials": summaries}, trials, checkpoint_maps

def evaluate(reports, protocol, input_failures=None):
    """reports are (source metadata, parsed report) pairs; retain failed inputs."""
    gate = protocol["numerical_gate"]
    levels = gate["paired_substeps"]
    if (len(levels) < 2 or levels != sorted(set(levels))
            or any(not isinstance(step, int) or step <= 0 for step in levels)):
        raise ValueError("Protocol substeps must be positive, strictly increasing levels")
    reference_steps = levels[-1]
    expected = {(q, step) for q in gate["densities"] for step in levels}
    loaded, checks, issues = {}, [], list(input_failures or [])
    for source, report in reports:
        try:
            key = (report["settings"]["jerk_density_rad2_s5"], report["settings"]["integration_substeps"])
            checked, trials, checkpoints = check_report(report, protocol)
            checked["source"] = source
            checks.append(checked)
            if key not in expected:
                issues.append({"source": source, "reason": f"unexpected density/substep {key}"})
            if key in loaded:
                issues.append({"source": source, "reason": f"duplicate density/substep {key}"})
            loaded[key] = (report, checked, trials, checkpoints)
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            issues.append({"source": source, "reason": str(error)})
    for key in sorted(expected-set(loaded)):
        issues.append({"reason": "missing density/substep report", "density": key[0], "substeps": key[1]})
    comparisons, pair_checks = [], []
    seeds = range(gate["first_seed"], gate["first_seed"]+gate["runs"])
    epochs = list(map(float, range(gate["duration_s"]+1)))
    for density in gate["densities"]:
        for steps in levels[:-1]:
            if (density, steps) not in loaded or (density, reference_steps) not in loaded:
                continue
            report, _, trials, checkpoints = loaded[density, steps]
            reference, _, ref_trials, ref_checkpoints = loaded[density, reference_steps]
            pairing = {"jerk_density_rad2_s5": density, "integration_substeps": steps,
                       "reference_substeps": reference_steps, "issues": []}
            differences = [key for key in PHYSICAL_METADATA if report.get(key) != reference.get(key)]
            if differences:
                pairing["issues"].append({"reason": "physical metadata mismatch", "fields": differences})
            for seed in seeds:
                if seed not in trials or seed not in ref_trials:
                    pairing["issues"].append({"seed": seed, "reason": "missing paired trial"})
                    continue
                for field in ("streams", "truth_refinement"):
                    if trials[seed].get(field) != ref_trials[seed].get(field):
                        pairing["issues"].append({"seed": seed, "reason": f"paired {field} differs"})
                for epoch in epochs:
                    row = {"jerk_density_rad2_s5": density, "integration_substeps": steps,
                           "reference_substeps": reference_steps, "seed": seed, "epoch_s": epoch}
                    try:
                        candidate = checkpoints[seed][epoch]
                        ref = ref_checkpoints[seed][epoch]
                        array(candidate["navigation_truth"], (23,), "candidate navigation truth")
                        array(ref["navigation_truth"], (23,), "reference navigation truth")
                        array(candidate["motion_truth"], (6,), "candidate motion truth")
                        array(ref["motion_truth"], (6,), "reference motion truth")
                        row["navigation_truth_identical"] = candidate["navigation_truth"] == ref["navigation_truth"]
                        row["motion_truth_identical"] = candidate["motion_truth"] == ref["motion_truth"]
                        if not row["navigation_truth_identical"] or not row["motion_truth_identical"]:
                            pairing["issues"].append({"seed": seed, "epoch_s": epoch,
                                                      "reason": "paired checkpoint truth differs"})
                        row.update(compare_checkpoint(candidate, ref, gate))
                        row["passed"] = (row["navigation_truth_identical"] and row["motion_truth_identical"]
                                         and row["state_gate_passed"] and row["covariance_gate_passed"])
                    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
                        row.update(passed=False, failure=str(error))
                        pairing["issues"].append({"seed": seed, "epoch_s": epoch, "reason": str(error)})
                    comparisons.append(row)
            pairing["passed"] = not pairing["issues"]
            pair_checks.append(pairing)
    inputs_valid = (not issues and len(checks) == len(expected)
                    and all(row["passed"] for row in checks)
                    and len(pair_checks) == (len(levels)-1)*len(gate["densities"])
                    and all(row["passed"] for row in pair_checks))
    candidates = []
    expected_count = len(gate["densities"])*gate["runs"]*len(epochs)
    for steps in levels[:-1]:
        rows = [r for r in comparisons if r["integration_substeps"] == steps]
        valid = [r for r in rows if "failure" not in r]
        def worst(field):
            if not valid:
                return None
            row = max(valid, key=lambda r: r[field])
            return {key: row[key] for key in ("jerk_density_rad2_s5", "seed", "epoch_s", field)}
        candidates.append({
            "integration_substeps": steps,
            "comparison_count": len(rows), "expected_comparison_count": expected_count,
            "passed": inputs_valid and len(rows) == expected_count and all(r["passed"] for r in rows),
            "worst_state_change": worst("maximum_state_change_in_reference_sigma"),
            "worst_covariance_change": worst("whitened_covariance_change_spectral_norm"),
            "failed_comparison_count": sum(not r["passed"] for r in rows),
        })
    chosen = next((r["integration_substeps"] for r in candidates if r["passed"]), None)
    return {
        "schema_version": 1, "status": "pass" if chosen is not None else "fail",
        "chosen_integration_substeps": chosen,
        "all_population_truth_and_pairing_gates_passed": inputs_valid,
        "scope": "Numerical sensitivity on the frozen short paired population; not statistical consistency or deployment qualification.",
        "selection_rule": f"Smallest passing level in {levels[:-1]} versus {reference_steps}; require every declared report, seed, epoch and physical-truth gate, including unsuccessful trials.",
        "covariance_method": "Assemble corrected-rate/alpha full27 blocks. Diagonal-scale positive covariance, Cholesky without jitter; whiten the full difference and take its largest singular value.",
        "symmetry_roundoff_limit": SYMMETRY_ROUNDOFF_LIMIT,
        "symmetry_handling": "Reject larger normalized asymmetry; average reciprocal entries below that numerical roundoff limit. Diagonal values are unchanged.",
        "gate": gate, "input_failures": issues, "report_checks": checks,
        "pairing_checks": pair_checks, "candidate_results": candidates, "comparisons": comparisons,
    }

def self_tests():
    rng = np.random.default_rng(6031)
    factor = np.eye(27)+.03*np.tril(rng.normal(size=(27, 27)))
    factor = np.logspace(-6, 3, 27)[:, None]*factor
    reference = factor@factor.T
    change = np.zeros((27, 27))
    change[0, 24] = change[24, 0] = .006
    candidate = reference+factor@change@factor.T
    def checkpoint(p, error):
        return {"navigation_covariance": p[:21, :21].tolist(),
                "motion_covariance": p[21:, 21:].tolist(),
                "navigation_motion_cross_covariance": p[:21, 21:].tolist(),
                "navigation_error": error[:21].tolist(), "motion_error": error[21:].tolist()}
    gate = {"maximum_state_change_in_reported_sigma": .02,
            "maximum_whitened_covariance_change_spectral_norm": .01}
    ref = checkpoint(reference, np.zeros(27))
    a = checkpoint(candidate, .01*np.sqrt(np.diag(reference)))
    result = compare_checkpoint(a, ref, gate)
    assert abs(result["maximum_state_change_in_reference_sigma"]-.01) < 1e-12
    assert abs(result["whitened_covariance_change_spectral_norm"]-.006) < 1e-12
    assert result["state_gate_passed"] and result["covariance_gate_passed"]
    equal = compare_checkpoint(ref, ref, gate)
    assert equal["maximum_state_change_in_reference_sigma"] == 0.
    assert equal["whitened_covariance_change_spectral_norm"] < 1e-12
    for corruption in ("zero_variance", "indefinite", "asymmetric"):
        bad = reference.copy()
        if corruption == "zero_variance":
            bad[0, 0] = 0.
        elif corruption == "indefinite":
            bad[0, 1] = bad[1, 0] = 2*math.sqrt(bad[0, 0]*bad[1, 1])
        else:
            bad[0, 1] += .1*math.sqrt(bad[0, 0]*bad[1, 1])
        try:
            compare_checkpoint(checkpoint(bad, np.zeros(27)), ref, gate)
        except (ValueError, np.linalg.LinAlgError):
            pass
        else:
            raise AssertionError(f"invalid covariance accepted: {corruption}")
    return {"scaled_full27_cross_covariance_oracle": "pass",
            "identical_checkpoint_control": "pass", "no_jitter_invalid_covariance_controls": "pass"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_tests(), indent=2))
        return
    if args.root is None or args.protocol is None or args.output is None:
        parser.error("--root, --protocol and --output are required")
    if args.output.exists():
        raise FileExistsError("Use a new receipt path; earlier gate evidence is immutable")
    protocol = read_json(args.protocol)
    reports, failures = [], []
    for path in sorted(args.root.glob("*/report.json")):
        source = {"path": str(path.resolve()), "sha256": sha256(path)}
        try:
            for name in ("command.json", "execution.json"):
                receipt = path.parent/name
                if receipt.exists():
                    source[name] = {"path": str(receipt.resolve()), "sha256": sha256(receipt),
                                    "contents": read_json(receipt)}
            reports.append((source, read_json(path)))
        except (ValueError, OSError) as error:
            failures.append({"source": source, "reason": str(error)})
    result = evaluate(reports, protocol, failures)
    result["protocol"] = {"path": str(args.protocol.resolve()), "sha256": sha256(args.protocol)}
    result["analysis_source"] = {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))}
    result["numpy_version"] = np.__version__
    result["algebra_self_checks"] = self_tests()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"],
        "chosen_integration_substeps": result["chosen_integration_substeps"],
        "candidate_results": result["candidate_results"], "receipt": str(args.output)}, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
