"""Independent symbolic navigation equations, used only by verification tools.

The Rust implementation contains hand-derived analytic derivatives. Here SymPy
differentiates the defining equations, including quaternion normalization. Both
use the paper's state order; no generated runtime source is imported here.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import sympy as sp

NOMINAL = 23
ERROR = 21
OMEGA = np.array([0.0, 0.0, 7.292115e-5])


def cross_matrix(v):
    return sp.Matrix([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def hamilton(p, q):
    p0, q0 = p[0], q[0]
    pv, qv = sp.Matrix(p[1:]), sp.Matrix(q[1:])
    return sp.Matrix([p0 * q0 - pv.dot(qv), *(p0 * qv + q0 * pv + pv.cross(qv))])


def rotation(q):
    scalar, vector = q[0], sp.Matrix(q[1:])
    return ((scalar**2 - vector.dot(vector)) * sp.eye(3)
            + 2 * vector * vector.T + 2 * scalar * cross_matrix(vector))


def unit_quaternion(rotvec):
    angle = np.linalg.norm(rotvec)
    if angle == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * np.asarray(rotvec) / angle]


@dataclass
class Step:
    start: np.ndarray
    euler: np.ndarray
    end: np.ndarray
    k0: np.ndarray
    k1: np.ndarray
    f0: np.ndarray
    u0: np.ndarray
    f1: np.ndarray
    u1: np.ndarray
    euler_state_map: np.ndarray
    euler_input_map: np.ndarray
    transition: np.ndarray
    input_jacobian: np.ndarray
    dt: float
    raw: np.ndarray


class SymbolicNavigation:
    """ECEF dynamics and four observation types with symbolic derivatives."""

    def __init__(self):
        z = sp.Matrix(sp.symbols("z0:23", real=True))
        u = sp.Matrix(sp.symbols("u0:6", real=True))
        geometry = sp.Matrix(sp.symbols("r0:6", real=True))
        c_es, c_cs = rotation(z[6:10]), rotation(z[16:20])
        omega = sp.Matrix([0, 0, sp.Rational("7.292115e-5")])
        x, v = z[:3, :], z[3:6, :]
        force, rate = u[:3, :] + z[10:13, :], u[3:, :] + z[13:16, :]
        radius = sp.sqrt(x.dot(x))
        mu, a, j2 = map(sp.Rational, ("3.986004418e14", "6378137", "1.08262982136857e-3"))
        gravity = (-mu / radius**3 * (x + sp.Rational(3, 2) * j2 * a**2 / radius**2
                   * (sp.diag(1, 1, 3) * x - 5 * x[2]**2 / radius**2 * x))
                   - cross_matrix(omega)**2 * x)
        rhs = sp.zeros(NOMINAL, 1)
        rhs[:3, :] = v
        rhs[3:6, :] = -2 * omega.cross(v) + gravity + c_es * force
        rhs[6:10, :] = (hamilton(z[6:10], [0, *rate])
                         - hamilton([0, *omega], z[6:10])) / 2

        lever_a = sp.Matrix([geometry[0], geometry[1], -z[21]])
        lever_r = sp.Matrix([-z[22], geometry[4], geometry[5]])
        rate_es = rate - c_es.T * omega
        rate_ec = c_cs * rate_es
        lever_a_sensor = c_cs.T * lever_a
        antenna_position = x + c_es * lever_a_sensor
        antenna_velocity = v + c_es * rate_es.cross(lever_a_sensor)
        rear_velocity = c_cs * c_es.T * v + rate_ec.cross(lever_r)
        observations = sp.Matrix([*antenna_position, *antenna_velocity,
                                  rear_velocity[1], rear_velocity[2],
                                  rate_ec[0], rate_ec[1]])

        self.symbols = (z, u, geometry)
        self.rhs = rhs
        self.observations = observations
        # CSE controls evaluator size; expressions are differentiated first.
        self._dynamics = sp.lambdify((z, u), [rhs, rhs.jacobian(z), rhs.jacobian(u)],
                                    "numpy", cse=True)
        self._observe = sp.lambdify((z, u, geometry),
                                   [observations, observations.jacobian(z), observations.jacobian(u)],
                                   "numpy", cse=True)
        # Independent first-order receiver model at the reported timestamp.
        # Differentiate its local time displacement directly with SymPy.
        receiver = observations[:6, :]
        timed_receiver = receiver - z[20] * (receiver.jacobian(z) * rhs)
        self._timed_receiver = sp.lambdify((z, u, geometry),
            [timed_receiver, timed_receiver.jacobian(z), timed_receiver.jacobian(u)],
            "numpy", cse=True)
        self._gravity = sp.lambdify((x,), [gravity, gravity.jacobian(x)], "numpy", cse=True)
        initialization = gravity + c_es * force
        self._gravity_initialization = sp.lambdify((z, u),
            [initialization, initialization.jacobian(z), initialization.jacobian(u)], "numpy", cse=True)

        q = sp.Matrix(sp.symbols("q0:4", real=True))
        normalized = q / sp.sqrt(q.dot(q))
        self._normalize_quaternion = sp.lambdify((q,),
                [normalized, normalized.jacobian(q)], "numpy", cse=True)
        delta = sp.Matrix(sp.symbols("d0:3", real=True))
        injected = hamilton([1, *(delta / 2)], q)
        lift = injected.jacobian(delta)
        self._lift = sp.lambdify((q,), lift, "numpy", cse=True)

        angle = sp.Matrix(sp.symbols("a0:3", real=True))
        theta = sp.sqrt(angle.dot(angle))
        exp_angle = sp.Matrix([sp.cos(theta / 2), *(sp.sin(theta / 2) * angle / theta)])
        # Differentiate Exp(a+epsilon) Exp(-a) at epsilon=0. Its vector part
        # gives one half of the local rotation-vector derivative.
        q_perturbed = exp_angle.subs(dict(zip(angle, angle + delta, strict=True)), simultaneous=True)
        inverse = sp.Matrix([exp_angle[0], *(-exp_angle[1:, :])])
        reset = hamilton(q_perturbed, inverse)[1:, :].jacobian(delta)
        reset = 2 * reset.subs(dict.fromkeys(delta, 0))
        self._reset_rotation = sp.lambdify((angle,), reset, "numpy", cse=True)

    def dynamics(self, state, raw):
        f, jac, noise = self._dynamics(state, raw)
        return np.asarray(f).ravel(), np.asarray(jac), np.asarray(noise)

    def observe(self, state, raw, geometry):
        value, jac, noise = self._observe(state, raw, geometry)
        return np.asarray(value).ravel(), np.asarray(jac), np.asarray(noise)

    def gravity(self, position):
        value, jac = self._gravity(position)
        return np.asarray(value).ravel(), np.asarray(jac)

    def gravity_initialization(self, state, raw):
        value, jac, noise = self._gravity_initialization(state, raw)
        return np.asarray(value).ravel(), np.asarray(jac) @ self.lift(state), np.asarray(noise)

    def normalize(self, raw):
        state, jac = np.asarray(raw).copy(), np.eye(NOMINAL)
        for start in (6, 16):
            q, n = self._normalize_quaternion(raw[start:start + 4])
            state[start:start + 4] = np.asarray(q).ravel()
            jac[start:start + 4, start:start + 4] = n
        return state, jac

    def lift(self, state):
        result = np.zeros((NOMINAL, ERROR))
        result[:6, :6] = np.eye(6)
        result[6:10, 6:9] = self._lift(state[6:10])
        result[10:16, 9:15] = np.eye(6)
        result[16:20, 15:18] = self._lift(state[16:20])
        result[20:, 18:] = np.eye(3)
        return result

    def project(self, state):
        result = self.lift(state).T
        result[6:9, 6:10] *= 4
        result[15:18, 16:20] *= 4
        return result

    def continuous(self, state, raw):
        f, ambient, _ = self.dynamics(state, raw)
        lift_dot = np.zeros((NOMINAL, ERROR))
        lift_dot[6:10, 6:9] = self._lift(f[6:10])
        lift_dot[16:20, 15:18] = self._lift(f[16:20])
        return self.project(state) @ (ambient @ self.lift(state) - lift_dot)

    def reset(self, correction):
        result = np.eye(ERROR)
        for start in (6, 15):
            angle = correction[start:start + 3]
            if np.linalg.norm(angle) > 0:
                result[start:start + 3, start:start + 3] = self._reset_rotation(angle)
        return result

    def step(self, state, raw, dt):
        k0, f0, u0 = self.dynamics(state, raw)
        euler, ne = self.normalize(state + dt * k0)
        k1, f1, u1 = self.dynamics(euler, raw)
        end, n1 = self.normalize(state + dt / 2 * (k0 + k1))
        me, ve = ne @ (np.eye(NOMINAL) + dt * f0), ne @ (dt * u0)
        m1 = n1 @ (np.eye(NOMINAL) + dt / 2 * (f0 + f1 @ me))
        v1 = n1 @ (dt / 2 * (u0 + f1 @ ve + u1))
        return Step(state, euler, end, k0, k1, f0, u0, f1, u1, me, ve,
                    self.project(end) @ m1 @ self.lift(state),
                    self.project(end) @ v1, dt, raw)

    def dense(self, step, epoch):
        beta = epoch**2 / (2 * step.dt)
        state, normalization = self.normalize(step.start + (epoch - beta) * step.k0 + beta * step.k1)
        m = normalization @ (np.eye(NOMINAL) + (epoch - beta) * step.f0
                               + beta * step.f1 @ step.euler_state_map)
        v = normalization @ ((epoch - beta) * step.u0
                               + beta * (step.f1 @ step.euler_input_map + step.u1))
        derivative = normalization @ ((1 - epoch / step.dt) * step.k0
                                       + epoch / step.dt * step.k1)
        return state, m, v, derivative

    def integrated_constraints(self, step, geometry):
        v0, h0, d0 = self.observe(step.start, step.raw, geometry)
        v1, h1, d1 = self.observe(step.euler, step.raw, geometry)
        return (step.dt / 2 * (v0[6:] + v1[6:]),
                step.dt / 2 * (h0[6:] + h1[6:] @ step.euler_state_map) @ self.lift(step.start),
                step.dt / 2 * (d0[6:] + h1[6:] @ step.euler_input_map + d1[6:]))

    def receiver_at_timestamp(self, state, raw, geometry):
        value, h, d = self._timed_receiver(state, raw, geometry)
        return np.asarray(value).ravel(), np.asarray(h), np.asarray(d)

    def gnss_at(self, step, geometry, epoch):
        state, m, v, _ = self.dense(step, epoch)
        value, h, d = self.receiver_at_timestamp(state, step.raw, geometry)
        return value, h @ m @ self.lift(step.start), h @ v + d

    def inject(self, state, delta):
        result = state.copy()
        result[:6] += delta[:6]
        result[10:16] += delta[9:15]
        result[20:] += delta[18:]
        for stored, error in ((6, 6), (16, 15)):
            q = unit_quaternion(delta[error:error + 3])
            old = state[stored:stored + 4]
            result[stored:stored + 4] = np.r_[q[0] * old[0] - q[1:] @ old[1:],
                q[0] * old[1:] + old[0] * q[1:] + np.cross(q[1:], old[1:])]
        return self.normalize(result)[0]
