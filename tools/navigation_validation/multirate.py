"""Independent references for accumulated navigation pseudo observations.

The small linear oracle retains every independent noise source as a separate
column. It checks the bounded prior/process split without implementing UDU.
The navigation fixture uses SymPy-derived raw RK2 maps and a full 25-coordinate
dense Gaussian distribution, including a GNSS correction inside the window.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model import ERROR, SymbolicNavigation, unit_quaternion

DIRECTORY = Path(__file__).resolve().parent
FIXTURE = DIRECTORY / "multirate_reference.csv"
PENDING = 4
JOINT = PENDING + ERROR


def averaged_white_noise():
    """Check actual averaging and expose the retained-sample counterexample."""
    intensity, sensitivity, prior, duration = .2, .4, .7, 2.
    # Fixed raw sampling throughout: only the correction cadence changes.
    raw_dt = np.full(200, duration / 200)
    expected = 1 / (1 / prior + sensitivity**2 * duration / intensity)
    results = []
    for stride in (1, 2, 10, 25):
        information = 1 / prior
        actual_variances = []
        for start in range(0, len(raw_dt), stride):
            intervals = raw_dt[start:start + stride]
            elapsed = intervals.sum()
            weights = intervals / elapsed
            actual_average_variance = np.sum(weights**2 * intensity / intervals)
            np.testing.assert_allclose(actual_average_variance, intensity / elapsed,
                                       rtol=3e-15)
            information += sensitivity**2 / actual_average_variance
            actual_variances.append(actual_average_variance)
        posterior = 1 / information
        np.testing.assert_allclose(posterior, expected, rtol=5e-15)
        actual_variances = np.asarray(actual_variances)
        gains = posterior * sensitivity / actual_variances
        actual_error_variance = ((1 - sensitivity * gains.sum())**2 * prior
                                 + np.sum(gains**2 * actual_variances))
        np.testing.assert_allclose(actual_error_variance, posterior, rtol=6e-15)
        results.append({"stride": stride, "posterior_variance": float(posterior),
                        "expected_nees": float(actual_error_variance / posterior)})
    irregular = np.array([.007, .013, .009, .011, .006, .014, .01, .008, .012, .01])
    elapsed = irregular.sum()
    actual = np.sum((irregular / elapsed)**2 * intensity / irregular)
    np.testing.assert_allclose(actual, intensity / elapsed, rtol=3e-15)
    # With a diffuse prior, replacing ten independent observations by one raw
    # residual and assigning the average covariance gives scalar NEES = 10.
    retained_actual = intensity / raw_dt[-1]
    falsely_assigned = intensity / raw_dt[:10].sum()
    ratio = retained_actual / falsely_assigned
    np.testing.assert_allclose(ratio, 10., rtol=2e-15)
    return {"raw_rate_hz": 100, "duration_s": duration, "cadences": results,
            "irregular_average_variance": float(actual),
            "latest_sample_scaled_variance_nees": float(ratio)}


def _condition(covariance, cross, innovation_covariance, residual, considered=()):
    gain = np.linalg.solve(innovation_covariance, cross.T).T
    gain[list(considered)] = 0.
    # The expanded Joseph expression also applies to explicitly considered
    # coordinates; ordinary P-KSK' would be wrong for those coordinates.
    posterior = (covariance - gain @ cross.T - cross @ gain.T
                 + gain @ innovation_covariance @ gain.T)
    return gain @ residual, (posterior + posterior.T) / 2, gain


def state_process_split():
    """Compare split moments to all-source conditioning across interruptions.

    This model has five navigation coordinates, two pending integrals, and
    three driven coordinates. The two static coordinates retain correlated
    prior uncertainty. Raw measurement noise drives prediction and constraints
    jointly. The two GNSS-like observations also use their current raw source.
    """
    rng = np.random.default_rng(28491)
    n, m, driven = 5, 2, np.arange(3)
    size, packed = n + m, len(driven) + m
    select = np.zeros((size, packed))
    select[:m, :m] = np.eye(m)
    select[m + driven, m + np.arange(len(driven))] = 1.
    initial_root = np.zeros((size, n))
    initial_root[m:] = np.diag([.8, .6, .7, .4, .3]) + np.tril(rng.normal(size=(n, n)) * .06, -1)
    source_root = initial_root.copy()
    source_mean = np.zeros(size)
    prior = initial_root @ initial_root.T
    phi, accumulated_h = np.eye(n), np.zeros((m, n))
    process = np.zeros((packed, packed))
    independent = np.zeros((m, m))
    split_mean = source_mean.copy()
    maximum_error, pending_corrections, shared_cross = 0., [], []
    observed_steps, cleared_steps = [], []
    intervals = [.013, .007, .009, .011, .012, .008]
    imu_root = np.linalg.cholesky(np.array([[.04, .006], [.006, .025]]))
    pseudo_intensity = np.array([[.06, .012], [.012, .045]])

    def live():
        mapping = np.zeros((size, size))
        mapping[:m, :m] = np.eye(m)
        mapping[:m, m:] = accumulated_h
        mapping[m:, m:] = phi
        result = mapping @ prior @ mapping.T + select @ process @ select.T
        result[:m, :m] += independent
        return result

    for index, dt in enumerate(intervals):
        valid = np.array([index != 3, True])
        if not np.all(valid):
            # An invalid family discards its own previous integral; a fresh
            # block is an independent reference realization of that reset.
            keep = np.r_[valid.astype(float), np.ones(n)]
            source_root *= keep[:, None]
            source_mean *= keep
            split_mean *= keep
            prior = keep[:, None] * live() * keep[None, :]
            phi, accumulated_h = np.eye(n), np.zeros((m, n))
            process.fill(0.)
            independent.fill(0.)
            cleared_steps.append(index)
        before = live()
        before_mean = split_mean.copy()
        old_source = source_root
        f = np.eye(n)
        f[:3] += dt * rng.normal(size=(3, n)) * .3
        a = dt * rng.normal(size=(m, n))
        a *= valid[:, None]
        transition = np.block([[np.eye(m), a], [np.zeros((n, m)), f]])
        b = np.zeros((n, 2))
        b[:3] = dt * rng.normal(size=(3, 2))
        direct = dt * rng.normal(size=(m, 2)) * valid[:, None]
        shared = np.vstack([direct, b]) @ imu_root / np.sqrt(dt)
        latent = np.zeros((size, 2))
        latent[:m] = dt**1.5 * rng.normal(size=(m, 2)) * valid[:, None]
        latent[m:m + 3] = np.sqrt(dt) * rng.normal(size=(3, 2)) * .01
        noise = np.hstack([shared, latent])
        independent_step = dt * pseudo_intensity * valid[:, None] * valid[None, :]
        independent_root = np.zeros((size, m))
        # Preserve the exact zero row of an unavailable coordinate.
        independent_root[:m] = (np.sqrt(dt) * valid[:, None]
                                 * np.linalg.cholesky(pseudo_intensity))
        offset = np.r_[dt * rng.normal(size=m) * valid, np.zeros(n)]
        source_mean = transition @ source_mean + offset
        source_root = np.hstack([transition @ old_source, noise, independent_root])
        split_mean = transition @ split_mean + offset
        process_transition = select.T @ transition @ select
        process_noise = select.T @ noise
        process = (process_transition @ process @ process_transition.T
                   + process_noise @ process_noise.T)
        accumulated_h += a @ phi
        phi = f @ phi
        independent += independent_step
        np.testing.assert_allclose(live(), source_root @ source_root.T,
                                   rtol=2e-13, atol=3e-15)
        if index in (1, 4):
            h = np.zeros((2, size))
            h[:, m:] = rng.normal(size=(2, n))
            direct_observation = np.hstack([
                rng.normal(size=(2, 2)) @ imu_root / np.sqrt(dt) * .04,
                rng.normal(size=(2, 2)) * np.sqrt(dt) * .008])
            receiver = np.array([[.09, .01], [.01, .07]])
            observed = np.array([.12, -.08]) * (index + 1)
            residual = observed - h @ before_mean
            observation_root = np.hstack([h @ old_source, direct_observation,
                                          np.zeros((2, m)), np.linalg.cholesky(receiver)])
            source_root = np.hstack([source_root, np.zeros((size, 2))])
            innovation = observation_root @ observation_root.T
            cross = source_root @ observation_root.T
            gain = np.linalg.solve(innovation, cross.T).T
            source_mean += gain @ residual
            source_root -= gain @ observation_root
            split_cross = transition @ before @ h.T + noise @ direct_observation.T
            split_innovation = h @ before @ h.T + direct_observation @ direct_observation.T + receiver
            correction, posterior, _ = _condition(live(), split_cross, split_innovation, residual)
            split_mean += correction
            pending_corrections.append(float(np.linalg.norm(correction[:m])))
            shared_cross.append(float(np.linalg.norm(noise @ direct_observation.T)))
            assert pending_corrections[-1] > 1e-5
            assert shared_cross[-1] > 1e-5
            # Rebase all pending/navigation correlations. The correction
            # cadence is not reset by this intermediate observation.
            prior = posterior
            phi, accumulated_h = np.eye(n), np.zeros((m, n))
            process.fill(0.)
            independent.fill(0.)
            observed_steps.append(index)
        reference = source_root @ source_root.T
        maximum_error = max(maximum_error, float(np.max(np.abs(live() - reference))))
        np.testing.assert_allclose(live(), reference, rtol=2e-12, atol=5e-15)
        np.testing.assert_allclose(split_mean, source_mean, rtol=2e-12, atol=5e-15)
        if not valid[0]:
            np.testing.assert_array_equal(reference[0], np.zeros(size))
            assert source_mean[0] == 0.

    observation_root = source_root[:m].copy()
    gain = np.linalg.solve(observation_root @ observation_root.T,
                           observation_root @ source_root.T).T
    reference_mean = source_mean + gain @ -source_mean[:m]
    reference_root = source_root - gain @ observation_root
    correction, posterior, _ = _condition(live(), live()[:, :m], live()[:m, :m], -split_mean[:m])
    np.testing.assert_allclose(split_mean + correction, reference_mean, rtol=2e-12, atol=5e-15)
    np.testing.assert_allclose(posterior, reference_root @ reference_root.T,
                               rtol=2e-12, atol=1e-14)
    assert np.linalg.eigvalsh(posterior[m:, m:])[0] > 0.
    return {"raw_intervals": len(intervals), "gnss_steps": observed_steps,
            "cleared_pending_steps": cleared_steps, "process_coordinates": packed,
            "joint_coordinates": size, "maximum_covariance_error": maximum_error,
            "pending_gnss_correction_norms": pending_corrections,
            "shared_raw_noise_cross_norms": shared_cross,
            "posterior_navigation_variances": np.diag(posterior)[m:].tolist()}


def _navigation_inputs():
    state = np.zeros(23)
    state[:3] = [4517590.8788, 0., 4487348.4089]
    state[3:6] = [16., -2., .1]
    state[6:10] = unit_quaternion(np.array([.2, -.5, .3]) / 3)
    state[10:16] = [.03, -.05, .02, .001, -.002, .0015]
    state[16:20] = unit_quaternion(np.array([.1, -.12, .03]))
    state[20:] = [.12, .8, 1.7]
    raw = np.array([[.7, 1.2, -9.6, .08, -.05, .6],
                    [.76, 1.16, -9.55, .085, -.046, .63],
                    [.72, 1.24, -9.61, .074, -.041, .58]])
    standard = np.array([1., 1.3, .8, .3, .2, .25, .03, .02, .04,
                         .02, .01, .03, .002, .0015, .001, .04, .05, .03, .02, .2, .3])
    imu = np.diag(np.sqrt([2e-3, 1.6e-3, 1.3e-3, 2e-6, 3e-6, 2e-6]))
    imu[0, 3], imu[1, 5] = .02, .008
    latent = np.diag([.003, .004, .002, .0002, .0003, .0001, .004])
    latent[0, 6] = .0015
    receiver = np.diag(np.sqrt([.5, .3, .8, .03, .04, .02]))
    receiver[0, 3] = .1
    intensity = np.array([.03, .05, 2e-4, 3e-4])
    return state, raw, standard, imu, latent, receiver, intensity


def _navigation_sources(model, step, geometry, imu, latent, epoch):
    """Raw source columns evaluated from symbolic maps, without factorization."""
    integral, a, direct = model.integrated_constraints(step, geometry)
    transition = np.block([[np.eye(PENDING), a],
                           [np.zeros((ERROR, PENDING)), step.transition]])
    shared = [np.vstack([direct, step.input_jacobian]) @ imu / np.sqrt(step.dt)]
    if epoch is None:
        snapshot = gnss_h = None
        observation = [np.zeros((6, 6))]
        gnss_instantaneous = np.zeros((6, ERROR))
    else:
        snapshot, gnss_h, gnss_direct = model.gnss_at(step, geometry, epoch)
        observation = [gnss_direct @ imu / np.sqrt(step.dt)]
        dense, _, _, derivative = model.dense(step, epoch)
        ambient = model.observe(dense, step.raw, geometry)[1][:6]
        gnss_instantaneous = ambient @ model.lift(dense)
        gnss_instantaneous[:, 18] -= ambient @ derivative
    midpoint = model.dense(step, step.dt / 2)[0]
    dynamics = model.continuous(midpoint, step.raw)
    h = model.observe(midpoint, step.raw, geometry)[1][6:] @ model.lift(midpoint)
    injection = np.zeros((ERROR, 7))
    injection[9:15, :6] = np.eye(6)
    injection[18, 6] = 1.
    b = injection @ latent
    ab, aab = dynamics @ b, dynamics @ dynamics @ b
    split = step.dt if epoch is None else epoch
    nodes, weights = np.polynomial.legendre.leggauss(2)
    for left, right in ((0., split), (split, step.dt)):
        if right <= left:
            continue
        for node, weight in zip(nodes, weights, strict=True):
            impulse = (left + right) / 2 + (right - left) * node / 2
            remaining = step.dt - impulse
            scale = np.sqrt(weight * (right - left) / 2)
            nav = b + remaining * ab + remaining**2 / 2 * aab
            pending = h @ (remaining * b + remaining**2 / 2 * ab)
            shared.append(scale * np.vstack([pending, nav]))
            current = np.zeros((6, 7))
            if epoch is not None and impulse <= epoch:
                span = epoch - impulse
                current = gnss_instantaneous @ (b + span * ab + span**2 / 2 * aab)
            observation.append(scale * current)
    return integral, transition, np.hstack(shared), snapshot, gnss_h, np.hstack(observation)


def navigation_values(model):
    """Full dense oracle: three raw steps, middle GNSS, final pseudo update."""
    state, raw, standard, imu, latent, receiver, intensity = _navigation_inputs()
    geometry, dt, epoch = np.zeros(6), .01, .0037
    covariance = np.zeros((JOINT, JOINT))
    covariance[PENDING:, PENDING:] = np.diag(standard**2)
    pending = np.zeros(PENDING)
    values = dict(initial_state=state.copy(), inputs=raw, geometry=geometry,
                  dt=[dt], stride=[3], gnss_step=[1], gnss_epoch=[epoch],
                  gnss_stamp_s=[dt + epoch + state[20]],
                  prior_variances=standard**2, imu_intensity=imu @ imu.T,
                  bias_clock_intensity=latent @ latent.T,
                  receiver_covariance=receiver @ receiver.T,
                  nhc_intensity=intensity[:2], turn_intensity=intensity[2:])
    considered = [PENDING + 18]
    static = PENDING + np.array([15, 16, 17, 19, 20])
    for index, sample in enumerate(raw):
        step = model.step(state, sample, dt)
        offset = epoch if index == 1 else None
        integral, transition, noise, snapshot, gnss_h, gnss_noise = _navigation_sources(
            model, step, geometry, imu, latent, offset)
        # The process-only packing is a structural property of the full model.
        np.testing.assert_allclose(noise[static], 0., atol=1e-22)
        prior = covariance.copy()
        covariance = transition @ prior @ transition.T + noise @ noise.T
        covariance[:PENDING, :PENDING] += np.diag(dt * intensity)
        pending += integral
        state, correction = step.end.copy(), np.zeros(ERROR)
        if offset is not None:
            observed = snapshot + np.array([.05, -.03, .08, .02, -.01, .015])
            observation = np.zeros((6, JOINT))
            observation[:, PENDING:] = gnss_h
            cross = transition @ prior @ observation.T + noise @ gnss_noise.T
            innovation = (observation @ prior @ observation.T
                          + gnss_noise @ gnss_noise.T + receiver @ receiver.T)
            delta, covariance, _ = _condition(covariance, cross, innovation,
                                               observed - snapshot, considered)
            correction = delta[PENDING:]
            pending += delta[:PENDING]
            state = model.inject(state, correction)
            reset = np.eye(JOINT)
            reset[PENDING:, PENDING:] = model.reset(correction)
            covariance = reset @ covariance @ reset.T
            values["gnss_receiver_value"] = observed
            values["middle_pending_correction"] = delta[:PENDING]
            assert np.linalg.norm(delta[:PENDING]) > 1e-6
        if index == len(raw) - 1:
            delta, covariance, _ = _condition(covariance, covariance[:, :PENDING],
                                               covariance[:PENDING, :PENDING], -pending, considered)
            correction = delta[PENDING:]
            state = model.inject(state, correction)
            reset = np.eye(JOINT)
            reset[PENDING:, PENDING:] = model.reset(correction)
            covariance = reset @ covariance @ reset.T
            # Consumed statistics are reset, including a rejected statistic in
            # production. All four observations are accepted in this fixture.
            pending.fill(0.)
            covariance[:PENDING] = 0.
            covariance[:, :PENDING] = 0.
        values[f"step_{index}_state"] = state.copy()
        values[f"step_{index}_covariance"] = covariance[PENDING:, PENDING:].copy()
        values[f"step_{index}_pending_mean"] = pending.copy()
        values[f"step_{index}_joint_covariance"] = covariance.copy()
        values[f"step_{index}_correction"] = correction.copy()
    return values


def fixtures(model, write):
    values = navigation_values(model)
    expected = [(key, np.atleast_2d(np.asarray(value, dtype=float)))
                for key, value in values.items()]
    if write:
        with FIXTURE.open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["case", "quantity", "rows", "columns", "row_major_values"])
            for key, array in expected:
                writer.writerow([0, key, *array.shape, *(f"{v:.16g}" for v in array.ravel())])
    with FIXTURE.open(newline="") as source:
        reader = csv.reader(source)
        next(reader)
        recorded = list(reader)
    assert len(recorded) == len(expected), "Multirate fixture record count differs."
    for row, (key, array) in zip(recorded, expected, strict=True):
        assert row[:4] == ["0", key, str(array.shape[0]), str(array.shape[1])]
        actual = np.array(list(map(float, row[4:]))).reshape(array.shape)
        np.testing.assert_allclose(actual, array, rtol=2e-12, atol=3e-14,
                                   err_msg=f"Stale multirate fixture {key}")
    return {"raw_steps": 3, "pseudo_stride": 3, "gnss_step": 1,
            "quantity_records": len(expected),
            "scalar_comparisons": sum(array.size for _, array in expected),
            "middle_pending_correction_norm": float(np.linalg.norm(values["middle_pending_correction"]))}


def validate(model, write=False):
    return {"averaging": averaged_white_noise(), "prior_process_split": state_process_split(),
            "symbolic_navigation": fixtures(model, write)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    options = parser.parse_args()
    print(json.dumps(validate(SymbolicNavigation(), options.write), indent=2))


if __name__ == "__main__":
    main()
