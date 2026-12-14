#!/usr/bin/env python3
"""Reproduce symbolic fixtures and check stated navigation-model expectations.

Use --write after an intentional formulation change; CI uses --check. These
fixtures are consumed by Rust tests, so the independent oracle reaches the
production implementation rather than comparing two Python implementations.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from model import ERROR, OMEGA, SymbolicNavigation, unit_quaternion
from motion_alignment import validate as validate_motion_alignment
from multirate import validate as validate_multirate

DIRECTORY = Path(__file__).resolve().parent
FIXTURE = DIRECTORY / "symbolic_reference.csv"
GRAVITY_GRID = DIRECTORY / "gravity_world_grid.csv"


def cases():
    lengths = [(0.8, 1.7), (-0.5, -1.3), (0.0, 0.0), (1.1, 2.2), (0.4, 0.0), (0.0, 1.3)]
    positions = [[4517590.8788, 0., 4487348.4089], [3194419.145, -3194419.145, 4487348.409],
                 [6378137., 0., 0.], [-2700000., 4300000., 3900000.], [15., -23., 6356772.],
                 [0., 6378137., 0.]]
    for index, (height, rear) in enumerate(lengths):
        state = np.zeros(23)
        state[:3] = positions[index]
        state[3:6] = [16.0 - index, -2.0 + .6 * index, .1 + .2 * index]
        state[6:10] = unit_quaternion(np.array([.2, -.5, .3]) * (index + 1) / 3)
        state[10:16] = [.03, -.05, .02, .001, -.002, .0015]
        state[16:20] = unit_quaternion(np.array([.1, -.12, .03]) * (index + 1))
        state[20:] = [(.12 if index % 2 == 0 else -.08), height, rear]
        raw = np.array([.7, 1.2, -9.6, .08, -.05, .6])
        raw += index * np.array([.02, -.03, .01, .01, -.02, -.07])
        geometry = np.array([.35, -.12, 0., 0., .08, .2]) if index == 3 else np.zeros(6)
        dt = [.01, .04, .12, .08, .005, .02][index]
        epoch = dt * [.37, .63, 0., 1., .2, .8][index]
        yield str(index), state, raw, geometry, dt, epoch


def expected_values(model):
    for index, state, raw, geometry, dt, epoch in cases():
        step = model.step(state, raw, dt)
        dense, m, v, derivative = model.dense(step, epoch)
        value, h, d = model.observe(state, raw, geometry)
        integral, a, direct = model.integrated_constraints(step, geometry)
        gnss, ag, dg = model.gnss_at(step, geometry, epoch)
        gravity, gradient = model.gravity(state[:3])
        gravity_init, gravity_init_h, gravity_init_d = model.gravity_initialization(state, raw)
        continuous = solve_ivp(lambda _, x: model.dynamics(x, raw)[0], (0., 1.), state,
            rtol=2e-12, atol=1e-13, method="DOP853").y[:, -1]
        correction = np.zeros(ERROR)
        correction[6:9] = np.array([.02, -.04, .03]) * (int(index) + 1)
        correction[15:18] = np.array([.08, -.03, 0.]) * (int(index) + 1)
        values = dict(state=state, input=raw, geometry=geometry, dt=[dt], epoch=[epoch],
            end=step.end, transition=step.transition, input_jacobian=step.input_jacobian,
            dense=dense, dense_transition=model.project(dense) @ m @ model.lift(state),
            dense_input_jacobian=model.project(dense) @ v,
            dense_time_derivative=model.project(dense) @ derivative,
            instantaneous_value=value, instantaneous_h=h @ model.lift(state), instantaneous_d=d,
            integral_value=integral, integral_h=a, integral_d=direct,
            gnss_value=gnss, gnss_h=ag, gnss_d=dg,
            gravity=gravity, gravity_gradient=gradient,
            continuous_transition=model.continuous(state, raw),
            continuous_1s=model.normalize(continuous)[0],
            correction=correction, reset=model.reset(correction), gravity_init=gravity_init,
            gravity_init_h=gravity_init_h, gravity_init_d=gravity_init_d)
        for key, array in values.items():
            array = np.atleast_2d(np.asarray(array, dtype=float))
            yield index, key, array
        if index == "0":
            for key, array in joint_reference(model, step, geometry, epoch).items():
                yield index, key, np.atleast_2d(np.asarray(array, dtype=float))


def joint_reference(model, step, geometry, epoch):
    """Independent complete-aperture common factor and full joint posterior.

    The delay is a considered parameter in this algebra case, so the deliberately
    general constraint residual cannot change its aperture association. Its prior,
    drift and every cross-covariance still participate in the calculation.
    """
    std = np.array([1., 1.3, .8, .3, .2, .25, .03, .02, .04,
                    .02, .01, .03, .002, .0015, .001, .04, .05, .03, .02, .2, .3])
    imu_factor = np.diag(np.sqrt([2e-3, 1.6e-3, 1.3e-3, 2e-6, 3e-6, 2e-6]))
    imu_factor[0, 3], imu_factor[1, 5] = .02, .008
    latent_factor = np.diag([.003, .004, .002, .0002, .0003, .0001, .004])
    latent_factor[0, 6] = .0015
    receiver_factor = np.diag(np.sqrt([.5, .3, .8, .03, .04, .02]))
    receiver_factor[0, 3] = .1
    nhc_intensity, turn_intensity = np.array([.03, .05]), np.array([2e-4, 3e-4])
    integral, a_constraint, d_constraint = model.integrated_constraints(step, geometry)
    snapshot, a_gnss, d_gnss = model.gnss_at(step, geometry, epoch)
    observed = snapshot + np.array([.05, -.03, .08, .02, -.01, .015])
    residual = np.r_[-integral, observed - snapshot]
    a_observation = np.vstack([a_constraint, a_gnss])
    d_observation = np.vstack([d_constraint, d_gnss])
    le = [step.transition @ np.diag(std), step.input_jacobian @ imu_factor / np.sqrt(step.dt)]
    ly = [a_observation @ np.diag(std), d_observation @ imu_factor / np.sqrt(step.dt)]

    midpoint = model.dense(step, step.dt / 2)[0]
    a = model.continuous(midpoint, step.raw)
    h_constraint = model.observe(midpoint, step.raw, geometry)[1][6:] @ model.lift(midpoint)
    dense, _, _, derivative = model.dense(step, epoch)
    _, h_gnss_ambient, _ = model.observe(dense, step.raw, geometry)
    h_gnss = h_gnss_ambient[:6] @ model.lift(dense)
    h_gnss[:, 18] -= h_gnss_ambient[:6] @ derivative
    injection = np.zeros((ERROR, 7))
    injection[9:15, :6] = np.eye(6)
    injection[18, 6] = 1.
    b = injection @ latent_factor
    ab, aab = a @ b, a @ a @ b
    nodes, weights = np.polynomial.legendre.leggauss(2)
    for left, right in ((0., epoch), (epoch, step.dt)):
        if right <= left:
            continue
        for node, weight in zip(nodes, weights, strict=True):
            impulse = (left + right) / 2 + (right - left) * node / 2
            remaining = step.dt - impulse
            scale = np.sqrt(weight * (right - left) / 2)
            le.append(scale * (b + remaining * ab + remaining**2 / 2 * aab))
            ny = np.zeros((10, 7))
            ny[:4] = h_constraint @ (remaining * b + remaining**2 / 2 * ab)
            if impulse <= epoch:
                span = epoch - impulse
                ny[4:] = h_gnss @ (b + span * ab + span**2 / 2 * aab)
            ly.append(scale * ny)
    independent = np.zeros((10, 10))
    independent[:4, :4] = np.diag(np.sqrt(step.dt * np.r_[nhc_intensity, turn_intensity]))
    independent[4:, 4:] = receiver_factor
    le.append(np.zeros((ERROR, 10)))
    ly.append(independent)
    le, ly = np.hstack(le), np.hstack(ly)
    covariance, cross = ly @ ly.T, le @ ly.T
    result = dict(joint_prior_variances=std**2, joint_imu_intensity=imu_factor @ imu_factor.T,
                  joint_bias_clock_intensity=latent_factor @ latent_factor.T,
                  joint_receiver_covariance=receiver_factor @ receiver_factor.T,
                  joint_nhc_intensity=nhc_intensity, joint_turn_intensity=turn_intensity,
                  joint_receiver_value=observed)
    gain = np.linalg.solve(covariance, cross.T).T
    # This explicit considered-coordinate policy is separate from the physical
    # observation: every other row uses every accepted residual, in both phases.
    gain[18] = 0.
    correction = gain @ residual
    posterior_factor = model.reset(correction) @ (le - gain @ ly)
    result["joint_full_correction"] = correction
    result["joint_full_covariance"] = posterior_factor @ posterior_factor.T
    return result


def fixtures(model, write):
    expected = list(expected_values(model))
    if write:
        with FIXTURE.open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["case", "quantity", "rows", "columns", "row_major_values"])
            for index, key, array in expected:
                writer.writerow([index, key, *array.shape, *(f"{v:.16g}" for v in array.ravel())])
    with FIXTURE.open(newline="") as source:
        reader = csv.reader(source)
        next(reader)
        actual = list(reader)
    assert len(actual) == len(expected), "Fixture record count differs; regenerate intentionally."
    for recorded, (index, key, array) in zip(actual, expected, strict=True):
        assert recorded[:4] == [index, key, str(array.shape[0]), str(array.shape[1])]
        data = np.array(list(map(float, recorded[4:]))).reshape(array.shape)
        # Ignore platform last-bit differences, far below the f32 runtime tolerance.
        np.testing.assert_allclose(data, array, rtol=2e-13, atol=2e-14,
                                   err_msg=f"Stale symbolic fixture {index}/{key}")
    return {"cases": 6, "quantity_records": len(expected),
            "scalar_comparisons": sum(array.size for _, _, array in expected)}


def gravity_world_grid(model, write):
    """Independent symbolic gravity/gradient at 105 geodetic grid locations."""
    rows = []
    semi_major, flattening = 6378137., 1. / 298.257223563
    eccentricity_squared = flattening * (2 - flattening)
    for latitude in (-90., -60., -30., 0., 30., 60., 90.):
        for longitude in (-170., -100., -30., 40., 110.):
            for height in (-400., 0., 10000.):
                lat, lon = np.deg2rad([latitude, longitude])
                radius = semi_major / np.sqrt(1 - eccentricity_squared * np.sin(lat)**2)
                position = np.array([(radius + height) * np.cos(lat) * np.cos(lon),
                    (radius + height) * np.cos(lat) * np.sin(lon),
                    (radius * (1 - eccentricity_squared) + height) * np.sin(lat)])
                gravity, gradient = model.gravity(position)
                rows.append(np.r_[latitude, longitude, height, position, gravity, gradient.ravel()])
    expected = np.asarray(rows)
    if write:
        with GRAVITY_GRID.open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["latitude_deg", "longitude_deg", "height_m", "x_e", "y_e", "z_e",
                             "g_x", "g_y", "g_z", *(f"gradient_{i}{j}" for i in range(3) for j in range(3))])
            writer.writerows([[f"{value:.16g}" for value in row] for row in expected])
    actual = np.loadtxt(GRAVITY_GRID, delimiter=",", skiprows=1)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)
    return {"geodetic_grid_points": len(rows), "height_range_m": [-400., 10000.]}


def rk2_convergence(model):
    _, initial, raw, _, _, _ = next(cases())
    duration = 1.0
    # Integrate the continuous equations independently; normalize only on output.
    reference = solve_ivp(lambda _, x: model.dynamics(x, raw)[0], (0., duration), initial,
                          rtol=2e-12, atol=1e-13, method="DOP853").y[:, -1]
    reference = model.normalize(reference)[0]
    errors = []
    for count in (20, 40, 80):
        state = initial.copy()
        for _ in range(count):
            state = model.step(state, raw, duration / count).end
        # Velocity avoids subtracting Earth-size position numbers.
        errors.append(float(np.linalg.norm(state[3:6] - reference[3:6])))
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    assert np.all((orders > 1.90) & (orders < 2.10)), (errors, orders)
    return {"steps": [20, 40, 80], "velocity_errors_mps": errors,
            "observed_orders": orders.tolist()}


def geometry_observability(model):
    state = np.zeros(23)
    state[0] = 6378137.
    state[6] = state[16] = 1.
    state[3] = 20.
    state[21:] = [.8, 1.7]
    geometry = np.zeros(6)
    raw = np.r_[0., 0., -9.8, OMEGA]
    _, jac, _ = model.observe(state, raw, geometry)
    straight = jac @ model.lift(state)
    np.testing.assert_allclose(straight[6:8, 20], 0., atol=1e-14)
    np.testing.assert_allclose(straight[8:, 15:18], 0., atol=1e-14)
    raw[5] += .3
    value, jac, _ = model.observe(state, raw, geometry)
    turning = jac @ model.lift(state)
    np.testing.assert_allclose(turning[6:8, 20], [-.3, 0.], atol=1e-14)
    np.testing.assert_allclose(turning[3:6, 19], 0., atol=1e-14)
    assert np.linalg.matrix_rank(turning[:3, [0, 1, 2, 19]]) == 3
    np.testing.assert_allclose(turning[8:, 15:18], [[0, .3, 0], [-.3, 0, 0]], atol=1e-14)
    np.testing.assert_allclose(value[6:8], [-.3 * state[22], 0.], atol=1e-14)
    # Positive car roll rotates the upward antenna toward +car lateral velocity.
    raw[5] -= .3
    raw[3] += .4
    value, _, _ = model.observe(state, raw, geometry)
    np.testing.assert_allclose(value[3:6] - state[3:6], [0., .4 * state[21], 0.], atol=1e-14)
    return {"straight_rear_length_information": 0,
            "planar_yaw_antenna_height_velocity_information": 0,
            "position_plus_height_columns": 4, "position_plus_height_rank": 3,
            "turn_tilt_rank": 2}


def rate_and_aperture():
    q, intensity, duration = .04, .2, 5.
    results = []
    for dt in (.1, .05, .01):
        count = round(duration / dt)
        covariance = np.zeros((2, 2))
        phi = np.array([[1., dt], [0., 1.]])
        b = np.array([dt * dt / 2, dt])
        information = 0.
        for _ in range(count):
            covariance = phi @ covariance @ phi.T + q / dt * np.outer(b, b)
            # Integral H=dt and R=intensity*dt describes fixed information per time.
            information += dt**2 / (intensity * dt)
        expected = q * np.array([[duration**3 / 3 - duration * dt**2 / 12, duration**2 / 2],
                                  [duration**2 / 2, duration]])
        np.testing.assert_allclose(covariance, expected, rtol=2e-13, atol=1e-13)
        np.testing.assert_allclose(information, duration / intensity, rtol=1e-13)
        results.append({"interval_s": dt, "velocity_variance": covariance[1, 1],
                        "position_variance": covariance[0, 0], "constraint_information": information})
    return {"duration_s": duration, "rates": results,
            "continuous_position_variance": q * duration**3 / 3,
            "held_aperture_variance_remainder": "q*T*dt^2/12"}


def common_noise_and_joint_conditioning():
    rng = np.random.default_rng(1213)
    # One physical source produces correlated prediction and observation noise.
    joint = rng.normal(size=(ERROR + 10, 43))
    le, ly = joint[:ERROR], joint[ERROR:]
    s, c = ly @ ly.T, le @ ly.T
    residual = rng.normal(size=10)
    k = np.linalg.solve(s, c.T).T
    for considered in (False, True):
        if considered:
            k = k.copy()
            k[18] = 0.
        posterior = (le - k @ ly) @ (le - k @ ly).T
        expanded = le @ le.T - k @ c.T - c @ k.T + k @ s @ k.T
        np.testing.assert_allclose(posterior, expanded, rtol=2e-13, atol=1e-13)
        permutation = rng.permutation(10)
        kp = np.linalg.solve(s[np.ix_(permutation, permutation)], c[:, permutation].T).T
        if considered:
            kp[18] = 0.
            np.testing.assert_allclose(posterior[18, 18], (le @ le.T)[18, 18], rtol=1e-13)
        else:
            np.testing.assert_allclose(posterior, le @ le.T - k @ c.T, rtol=2e-13, atol=1e-13)
        np.testing.assert_allclose(k @ residual, kp @ residual[permutation], rtol=1e-13, atol=1e-13)
        assert np.linalg.eigvalsh(posterior)[0] > 0.
    # H has no direct x sensitivity, but Cov(x, tilt)=0.8 carries information.
    # A third, uncorrelated coordinate must retain both its mean and variance.
    p = np.array([[1., .8, 0.], [.8, 1., 0.], [0., 0., 2.]])
    h = np.array([[0., 1., 0.]])
    s_small = h @ p @ h.T + .25
    k_small = np.linalg.solve(s_small, h @ p).T
    np.testing.assert_allclose(k_small[:, 0], [.64, .8, 0.], rtol=1e-15, atol=1e-15)
    posterior = p - k_small @ h @ p
    np.testing.assert_allclose(posterior, [[.488, .16, 0.], [.16, .2, 0.], [0., 0., 2.]], rtol=1e-15, atol=1e-15)
    k_considered = k_small.copy()
    k_considered[0] = 0.
    posterior_considered = p - k_considered @ h @ p - p @ h.T @ k_considered.T + k_considered @ s_small @ k_considered.T
    np.testing.assert_allclose(posterior_considered, [[1., .16, 0.], [.16, .2, 0.], [0., 0., 2.]], rtol=1e-15, atol=1e-15)
    # A transparent one-source case catches accidental independent copies.
    prior, shared, receiver = 1., 4., 1.
    correct_cross = prior + shared
    correct_innovation = prior + shared + receiver
    correct_posterior = prior + shared - correct_cross**2 / correct_innovation
    independent_posterior = prior + shared - prior**2 / correct_innovation
    assert abs(correct_posterior - independent_posterior) > 3.9
    return {"shared_source_posterior": correct_posterior,
            "incorrect_independent_copy_posterior": independent_posterior,
            "residual_permutation_invariant": True,
            "correlated_unobserved_coordinate_gain": float(k_small[0, 0]),
            "correlated_coordinate_posterior_variance": float(posterior[0, 0]),
            "explicit_considered_coordinate_variance": float(posterior_considered[0, 0]),
            "uncorrelated_coordinate_variance": float(posterior[2, 2])}


def clock_drift_epoch():
    q, duration, epoch, slope = .004, .12, .041, np.array([-17., 2., -.3])
    nodes, weights = np.polynomial.legendre.leggauss(2)
    factors = []
    for left, right in ((0., epoch), (epoch, duration)):
        for node, weight in zip(nodes, weights, strict=True):
            time = (left + right) / 2 + (right - left) * node / 2
            kernel = np.r_[1., slope if time <= epoch else np.zeros(3)]
            factors.append(np.sqrt(q * weight * (right - left) / 2) * kernel)
    factor = np.stack(factors, axis=1)
    covariance = factor @ factor.T
    expected = np.zeros((4, 4))
    expected[0, 0] = q * duration
    expected[0, 1:] = expected[1:, 0] = q * epoch * slope
    expected[1:, 1:] = q * epoch * np.outer(slope, slope)
    np.testing.assert_allclose(covariance, expected, rtol=3e-15, atol=1e-16)
    return {"clock_endpoint_variance": covariance[0, 0],
            "post_observation_source_effect_on_observation": 0.,
            "maximum_covariance_error": float(np.max(np.abs(covariance - expected)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="Regenerate checked-in symbolic fixtures")
    action.add_argument("--check", action="store_true", help="Check fixtures and theoretical expectations")
    parser.add_argument("--report", type=Path, help="Write a machine-readable result outside the runtime")
    options = parser.parse_args()
    model = SymbolicNavigation()
    report = dict(symbolic=fixtures(model, options.write), gravity_grid=gravity_world_grid(model, options.write), rk2=rk2_convergence(model),
                  geometry=geometry_observability(model), rate=rate_and_aperture(),
                  joint_conditioning=common_noise_and_joint_conditioning(), clock=clock_drift_epoch(),
                  motion_alignment=validate_motion_alignment(options.write),
                  multirate=validate_multirate(model, options.write))
    if options.report:
        options.report.parent.mkdir(parents=True, exist_ok=True)
        options.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
