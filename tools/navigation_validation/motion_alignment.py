#!/usr/bin/env python3
"""Independent coarse-alignment rotation and joint uncertainty checks.

The symbolic construction uses a different TRIAD basis from the Rust code.
SciPy's two-vector alignment supplies a separate finite-difference oracle.
The Monte Carlo experiment evaluates nonlinear initialization from noisy quiet
IMU, subsequent IMU, receiver velocity, bias and clock sources. It checks the
shared final velocity in sensor attitude, car course and mounting, rather than
assigning independent uncertainty to those derived quantities.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.spatial.transform import Rotation

FIXTURE = Path(__file__).with_name("motion_alignment_reference.csv")


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def tangent(derivative, rotation):
    matrix = derivative @ rotation.T
    return np.array([matrix[2, 1] - matrix[1, 2],
                     matrix[0, 2] - matrix[2, 0],
                     matrix[1, 0] - matrix[0, 1]]) / 2


class SymbolicTriad:
    def __init__(self):
        values = sp.symbols("f0:3 a0:3 u0:3 b0:3", real=True)
        f, a, up, beta = [sp.Matrix(values[i:i + 3]) for i in range(0, 12, 3)]

        def basis(primary, secondary):
            first = primary / sp.sqrt(primary.dot(primary))
            normal = primary.cross(secondary)
            second = normal / sp.sqrt(normal.dot(normal))
            return sp.Matrix.hstack(first, second, first.cross(second))

        rotation = basis(up, beta) * basis(f, a).T
        derivative = rotation.reshape(9, 1).jacobian(values)
        self.evaluate = sp.lambdify((values,), (rotation, derivative), "numpy", cse=True)

    def rotation_and_jacobian(self, values):
        rotation, derivative = self.evaluate(np.asarray(values))
        jacobian = np.column_stack([
            tangent(derivative[:, k].reshape(3, 3), rotation) for k in range(12)
        ])
        return rotation, jacobian


def cases():
    # Target vectors remain non-collinear; rotations span the whole sphere.
    euler = [(20., 3., 4.), (269.5, 1.7, 181.1), (0., 0., 180.),
             (110., 180., 0.), (-130., 85., 30.), (-45., -50., 130.),
             (170., 20., -100.), (15., -75., 179.9)]
    for index, angles in enumerate(euler):
        rotation = Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()
        frame = Rotation.from_rotvec(np.array([.4, -.2, .7]) * index).as_matrix()
        up = frame @ np.array([0., 0., -9.81])
        beta = frame @ np.array([3. + .7 * index, -1. + .3 * index, -35. - index])
        yield str(index), np.r_[rotation.T @ up, rotation.T @ beta, up, beta], rotation


def check_fixture(model, write=False):
    expected = []
    for index, values, truth in cases():
        rotation, jacobian = model.rotation_and_jacobian(values)
        np.testing.assert_allclose(rotation, truth, rtol=1e-13, atol=2e-14)
        expected.extend([(index, "input", values[None, :]),
                         (index, "rotation", rotation),
                         (index, "jacobian", jacobian)])
    if write:
        with FIXTURE.open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["case", "quantity", "rows", "columns", "row_major_values"])
            for index, key, array in expected:
                writer.writerow([index, key, *array.shape,
                                 *(f"{value:.16g}" for value in array.ravel())])
    with FIXTURE.open(newline="") as source:
        recorded = list(csv.reader(source))[1:]
    assert len(recorded) == len(expected)
    for row, (index, key, array) in zip(recorded, expected, strict=True):
        assert row[:4] == [index, key, str(array.shape[0]), str(array.shape[1])]
        actual = np.array(list(map(float, row[4:]))).reshape(array.shape)
        np.testing.assert_allclose(actual, array, rtol=2e-13, atol=2e-14,
                                   err_msg=f"Stale coarse-alignment fixture {index}/{key}")
    return {"cases": 8, "scalar_comparisons": sum(a.size for _, _, a in expected)}


def independent_derivative_check(model):
    def solve(values):
        f, a, up, beta = values.reshape(4, 3)
        return Rotation.align_vectors([up, beta], [f, a], weights=[np.inf, 1.])[0]

    maximum = 0.
    for _, values, _ in cases():
        rotation, jacobian = model.rotation_and_jacobian(values)
        reference = solve(values)
        np.testing.assert_allclose(rotation, reference.as_matrix(), rtol=2e-13, atol=2e-14)
        numerical = np.empty((3, 12))
        for k in range(12):
            delta = np.zeros(12)
            delta[k] = 2e-6 * max(1., abs(values[k]))
            plus = (solve(values + delta) * reference.inv()).as_rotvec()
            minus = (solve(values - delta) * reference.inv()).as_rotvec()
            numerical[:, k] = (plus - minus) / (2 * delta[k])
        maximum = max(maximum, float(np.max(np.abs(numerical - jacobian))))
        np.testing.assert_allclose(numerical, jacobian, rtol=1e-7, atol=2e-9)
    return {"left_error_jacobian_columns": 12, "maximum_finite_difference_error": maximum,
            "upside_down_and_oblique_rotations": True}


def nonlinear_basis(primary, secondary):
    """Batch rotation via orthogonal projection, independent of the symbolic basis."""
    z = primary / np.linalg.norm(primary, axis=-1, keepdims=True)
    horizontal = secondary - z * np.sum(z * secondary, axis=-1, keepdims=True)
    x = horizontal / np.linalg.norm(horizontal, axis=-1, keepdims=True)
    return np.stack([x, np.cross(z, x), z], axis=-1)


def force_integral(rotation_vector, force, duration):
    """Exact constant-input integral, T J_left(omega*T) f."""
    squared = np.sum(rotation_vector**2, axis=-1, keepdims=True)
    angle = np.sqrt(squared)
    safe_squared = np.maximum(squared, 1e-16)
    a = np.where(squared < 1e-6, .5 - squared / 24 + squared**2 / 720,
                 (1 - np.cos(angle)) / safe_squared)
    b = np.where(squared < 1e-6, 1 / 6 - squared / 120 + squared**2 / 5040,
                 (angle - np.sin(angle)) / (safe_squared * np.maximum(angle, 1e-8)))
    cross = np.cross(rotation_vector, force)
    return duration * (force + a * cross + b * np.cross(rotation_vector, cross))


def preintegration_derivative_check():
    maximum = 0.
    for dt in (.013, .2, 1.3):
        for _, _, before in list(cases())[:4]:
            force, rate = np.array([-.3, .7, 9.8]), np.array([.23, -.1, .48])
            after = before @ Rotation.from_rotvec(dt * rate).as_matrix()
            force0, force1 = before @ force, after @ force
            gamma = before @ force_integral(dt * rate, np.eye(3), dt).T
            jacobian = np.zeros((6, 9))
            jacobian[:3, :3], jacobian[:3, 6:] = np.eye(3), gamma
            jacobian[3:, :3] = -.5 * dt * skew(force0 + force1)
            jacobian[3:, 3:6] = .5 * dt * (before + after)
            jacobian[3:, 6:] = -.5 * dt * skew(force1) @ gamma

            def step(change):
                start = Rotation.from_rotvec(change[:3]).as_matrix() @ before
                end = start @ Rotation.from_rotvec(dt * (rate + change[6:])).as_matrix()
                force_changed = force + change[3:6]
                integral = .5 * dt * (start + end) @ force_changed
                return np.r_[Rotation.from_matrix(end @ after.T).as_rotvec(), integral]

            numerical = np.empty_like(jacobian)
            for k in range(9):
                delta = np.zeros(9)
                delta[k] = 1e-6
                numerical[:, k] = (step(delta) - step(-delta)) / (2 * delta[k])
            maximum = max(maximum, float(np.max(np.abs(numerical - jacobian))))
            np.testing.assert_allclose(jacobian, numerical, rtol=1e-7, atol=3e-9)
    return {"cases": 12, "maximum_finite_difference_error": maximum}


def earth_bias_transport_derivative_check():
    """Check finite Earth-bias rotation with fixed nominal bias sensitivities.

    This is an independent central-difference check of E.T R K A, where
    K = Exp(J R.T Omega). It covers both the original-orientation direction and
    a left error of the uncorrected preintegration A. Long elapsed times expose
    the error in replacing K/J_left by identity; they do not establish accuracy
    of the first-order bias approximation for long acquisition trajectories.
    The complete geometry fixed point and its covariance are outside this check.
    """
    earth_rate = np.array([0., 0., 7.292115e-5])
    initial = Rotation.from_rotvec([2.7, -.4, 1.1]).as_matrix()
    relative = Rotation.from_rotvec([.8, .3, -.5]).as_matrix()
    durations = (2., 30., 120., 1800.)
    maximum, omitted_errors = 0., []
    for elapsed in durations:
        sensitivity = elapsed * Rotation.from_rotvec([.15, -.3, .1]).as_matrix()
        earth = Rotation.from_rotvec(earth_rate * elapsed).as_matrix()
        correction = sensitivity @ initial.T @ earth_rate
        transport = Rotation.from_rotvec(correction).as_matrix()
        left = force_integral(correction, np.eye(3), 1.).T
        nominal = earth.T @ initial @ transport @ relative
        analytic, numerical, omitted = [], [], []
        for column in range(6):
            original_error = np.eye(3)[column] if column < 3 else np.zeros(3)
            relative_error = np.eye(3)[column - 3] if column >= 3 else np.zeros(3)
            de = initial.T @ skew(earth_rate) @ original_error
            analytic.append(earth.T @ (
                original_error + initial @ (
                    transport @ relative_error + left @ sensitivity @ de)))
            omitted.append(earth.T @ (
                original_error + initial @ (relative_error + sensitivity @ de)))

            def evaluate(step):
                changed = Rotation.from_rotvec(step * original_error).as_matrix() @ initial
                corrected = Rotation.from_rotvec(sensitivity @ changed.T @ earth_rate).as_matrix()
                shifted = (earth.T @ changed @ corrected
                           @ Rotation.from_rotvec(step * relative_error).as_matrix() @ relative)
                return Rotation.from_matrix(shifted @ nominal.T).as_rotvec()

            numerical.append((evaluate(1e-6) - evaluate(-1e-6)) / 2e-6)
        numerical, analytic = np.array(numerical), np.array(analytic)
        error = float(np.max(np.abs(numerical - analytic)))
        maximum = max(maximum, error)
        np.testing.assert_allclose(analytic, numerical, rtol=1e-8, atol=1e-9)
        omitted_errors.append(float(np.max(np.abs(numerical - omitted))))
    # The test must distinguish the corrected direction from the actual
    # omitted-transport bug, including at a short two-second elapsed time.
    assert min(omitted_errors) > 1e-5
    return {"cases": len(durations), "direction_columns": 6,
            "earth_rate_radps": float(np.linalg.norm(earth_rate)),
            "elapsed_times_s": durations,
            "maximum_finite_difference_error": maximum,
            "omitted_transport_error_range": [min(omitted_errors), max(omitted_errors)],
            "fixed_nominal_preintegration_sensitivities": True,
            "validates_complete_acquisition_covariance": False}


def joint_monte_carlo(model):
    rng = np.random.default_rng(20261213)
    count, duration = 40000, 2.0
    # A fixed oblique NED-to-ECEF map exercises every covariance component.
    en = Rotation.from_rotvec([.6, -.3, .8]).as_matrix()
    course = -2.36
    ec = en @ Rotation.from_rotvec([0., 0., course]).as_matrix()
    mount = Rotation.from_euler("ZYX", [269.5, 1.7, 181.1], degrees=True).as_matrix()
    es = ec @ mount
    gravity = en @ np.array([0., 0., 9.81])
    velocity0 = np.zeros(3)
    velocity1 = ec @ np.array([4., 0., 0.])
    acceleration1 = ec @ np.array([2., 0., 0.])
    force = es.T @ -gravity
    alpha = es.T @ (velocity1 - velocity0 - duration * gravity)
    dynamic_force = alpha / duration
    values = np.r_[force, alpha, -gravity, velocity1 - duration * gravity]
    rotation, triad_jacobian = model.rotation_and_jacobian(values)
    np.testing.assert_allclose(rotation, es, rtol=1e-13, atol=2e-14)

    # Quiet IMU(6), accelerometer correction(3), new IMU(6), first and
    # last receiver velocity(6), NED car-tilt prior(2), clock(1).
    factor = np.diag(np.r_[[.004] * 3, [.0003] * 3, [.008] * 3,
                           [.004] * 3, [.0002] * 3, [.012] * 6,
                           [.002, .006], .002])
    factor[0, 4] = .001
    factor[10, 13] = .001
    sources = factor.shape[0]
    jacobian = np.zeros((16, sources))
    course_columns = np.zeros(sources)
    course_gradient = np.array([-np.sin(course), np.cos(course), 0.]) / 4
    for k in range(sources):
        source = factor[:, k]
        bias_f, bias_g = source[6:9], -source[3:6]
        rate = bias_g + source[12:15]
        df = source[:3] + bias_f
        da = duration * (bias_f + source[9:12]) - duration**2 / 2 * skew(dynamic_force) @ rate
        dv0 = source[15:18]
        dv1 = source[18:21] + acceleration1 * source[23]
        dr = triad_jacobian @ np.r_[df, da, np.zeros(3), dv1 - dv0]
        sensor_error = dr + es @ (duration * rate)
        dcourse = course_gradient @ en.T @ dv1
        car_error = en @ np.r_[source[21:23], dcourse]
        jacobian[:, k] = np.r_[dv1, sensor_error, ec.T @ (sensor_error - car_error),
                              bias_f, bias_g, source[23]]
        course_columns[k] = dcourse
    predicted = jacobian @ jacobian.T

    draws = rng.standard_normal((count, sources)) @ factor.T
    bias_f, bias_g = draws[:, 6:9], -draws[:, 3:6]
    angle = duration * (bias_g + draws[:, 12:15])
    measured_force = force + draws[:, :3] + bias_f
    integrated = force_integral(angle, dynamic_force + bias_f + draws[:, 9:12], duration)
    v0 = velocity0 + draws[:, 15:18]
    v1 = velocity1 + draws[:, 18:21] + draws[:, 23, None] * acceleration1
    beta = v1 - v0 - duration * gravity
    initial = nonlinear_basis(np.broadcast_to(-gravity, beta.shape), beta) @ np.swapaxes(
        nonlinear_basis(measured_force, integrated), -1, -2)
    sensor = initial @ Rotation.from_rotvec(angle).as_matrix()
    velocity_n = v1 @ en
    headings = np.arctan2(velocity_n[:, 1], velocity_n[:, 0])
    car_tilt = np.column_stack([draws[:, 21:23], np.zeros(count)])
    car_yaw = np.column_stack([np.zeros((count, 2)), headings])
    car = en @ Rotation.from_rotvec(car_tilt).as_matrix() @ Rotation.from_rotvec(car_yaw).as_matrix()
    mounts = np.swapaxes(car, -1, -2) @ sensor
    samples = np.column_stack([
        v1 - velocity1, Rotation.from_matrix(sensor @ es.T).as_rotvec(),
        Rotation.from_matrix(mounts @ mount.T).as_rotvec(), bias_f, bias_g, draws[:, 23],
    ])
    observed = np.cov(samples, rowvar=False, ddof=1)
    sigma = np.sqrt(np.diag(predicted))
    normalized_error = np.max(np.abs(observed - predicted) / np.outer(sigma, sigma))
    assert normalized_error < .045, normalized_error

    # Sensor and mount errors reconstruct the same car attitude. Its uncertainty
    # is precisely the NED tilt prior and the velocity-derived course error.
    car_projection = np.zeros((3, 16))
    car_projection[:, 3:6], car_projection[:, 6:9] = np.eye(3), -ec
    car_factor = car_projection @ jacobian
    expected_car = en @ np.vstack([factor[21], factor[22], course_columns])
    np.testing.assert_allclose(car_factor, expected_car, rtol=1e-11, atol=1e-15)

    # An independently copied final velocity loses real correlations and changes
    # mounting covariance, even if its standalone course variance is identical.
    incorrect = np.column_stack([jacobian, np.zeros((16, 3))])
    for j, k in enumerate(range(18, 21)):
        mount_course = ec.T @ en[:, 2] * course_columns[k]
        incorrect[6:9, k] += mount_course
        incorrect[6:9, sources + j] = -mount_course
    incorrect_covariance = incorrect @ incorrect.T
    covariance_difference = np.linalg.norm(incorrect_covariance - predicted)
    assert covariance_difference > 1e-5
    return {"samples": count, "source_columns": sources, "earth_rate_radps": 0.,
            "maximum_covariance_error_in_sigma_units": float(normalized_error),
            "independent_velocity_copy_covariance_difference": float(covariance_difference),
            "quiet_accel_gyro_correlation": True, "accelerometer_and_gyro_corrections": True,
            "clock_velocity_correlation": True, "car_mount_cross_covariance_retained": True}


def validate(write=False):
    model = SymbolicTriad()
    return {"symbolic": check_fixture(model, write),
            "independent_derivatives": independent_derivative_check(model),
            "preintegration_derivatives": preintegration_derivative_check(),
            "earth_bias_transport_derivatives": earth_bias_transport_derivative_check(),
            "joint_monte_carlo": joint_monte_carlo(model)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    options = parser.parse_args()
    print(json.dumps(validate(options.write), indent=2))
