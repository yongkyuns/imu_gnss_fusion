//! ECEF strapdown mechanization and the exact analytic derivative of Heun RK2.
//!
//! The one physical interval mean is held in both stages. Directional evaluation
//! of the sparse stored-coordinate derivatives avoids storing 23-by-23 ambient
//! matrices. This is analytic linear algebra, not numerical differentiation.

use super::math::*;
use super::measurement::{self, Geometry, Model};
use super::state::{ErrorMatrix, ErrorState, InputJacobian, ModelError, NOMINAL_DIM, NominalState};

/// Fixed-calibrated interval means in sensor axes, SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuInput {
    pub specific_force: [f32; 3],
    pub angular_rate: [f32; 3],
}
impl ImuInput {
    pub fn is_finite(&self) -> bool {
        self.specific_force
            .iter()
            .chain(self.angular_rate.iter())
            .all(|x| x.is_finite())
    }
}

/// State and derivatives at an offset within the same physical input aperture.
#[derive(Clone, Copy, Debug)]
pub struct DensePrediction {
    pub state: NominalState,
    pub transition: ErrorMatrix,
    pub input_jacobian: InputJacobian,
    /// Tangent representation J_minus times the stored-coordinate time derivative.
    pub time_derivative: ErrorState,
}

/// One two-stage prediction; no history or independent copies of sample noise.
#[derive(Clone, Copy, Debug)]
pub struct Prediction {
    pub start: NominalState,
    pub euler: NominalState,
    pub end: NominalState,
    pub transition: ErrorMatrix,
    pub input_jacobian: InputJacobian,
    pub input: ImuInput,
    pub dt: f32,
    k0: [f32; NOMINAL_DIM],
    k1: [f32; NOMINAL_DIM],
    raw_euler: [[f32; 4]; 2],
    derivative_start: DynamicsDerivative,
    derivative_euler: DynamicsDerivative,
}

impl Prediction {
    pub fn new(state: &NominalState, input: ImuInput, dt: f32) -> Result<Self, ModelError> {
        state.validate()?;
        if !dt.is_finite() || dt <= 0. {
            return Err(ModelError::InvalidDuration);
        }
        if !input.is_finite() {
            return Err(ModelError::InvalidInput);
        }
        let (derivative_start, k0) = DynamicsDerivative::new(state, input);
        let (euler, raw_euler) = advance(state, k0.map(|x| dt * x))?;
        let (derivative_euler, k1) = DynamicsDerivative::new(&euler, input);
        let delta = core::array::from_fn(|i| 0.5 * dt * (k0[i] + k1[i]));
        let (end, _) = advance(state, delta)?;
        let mut p = Self {
            start: *state,
            euler,
            end,
            derivative_start,
            derivative_euler,
            transition: [[0.; 21]; 21],
            input_jacobian: [[0.; 6]; 21],
            input,
            dt,
            k0,
            k1,
            raw_euler,
        };
        let d = p.dense(dt)?;
        p.transition = d.transition;
        p.input_jacobian = d.input_jacobian;
        if !p
            .transition
            .iter()
            .flatten()
            .chain(p.input_jacobian.iter().flatten())
            .all(|x| x.is_finite())
        {
            return Err(ModelError::InvalidState);
        }
        Ok(p)
    }

    pub fn dense(&self, offset: f32) -> Result<DensePrediction, ModelError> {
        let (state, raw) = self.state_and_normalization_at(offset)?;
        let beta = offset * offset / (2. * self.dt);
        let mut transition = [[0.; 21]; 21];
        let mut input_jacobian = [[0.; 6]; 21];
        for col in 0..27 {
            let (d0, dk0, _de, dk1) = self.direction(col);
            let dr = core::array::from_fn(|i| d0[i] + (offset - beta) * dk0[i] + beta * dk1[i]);
            let tangent = state.project(&normalize_direction(raw, dr));
            for r in 0..21 {
                if col < 21 {
                    transition[r][col] = tangent[r];
                } else {
                    input_jacobian[r][col - 21] = tangent[r];
                }
            }
        }
        let fraction = offset / self.dt;
        let derivative =
            core::array::from_fn(|i| (1. - fraction) * self.k0[i] + fraction * self.k1[i]);
        let time_derivative = state.project(&normalize_direction(raw, derivative));
        Ok(DensePrediction {
            state,
            transition,
            input_jacobian,
            time_derivative,
        })
    }

    /// Dense nominal trajectory without derivative work, for quadrature nodes.
    pub fn state_at(&self, offset: f32) -> Result<NominalState, ModelError> {
        self.state_and_normalization_at(offset)
            .map(|(state, _)| state)
    }

    fn state_and_normalization_at(
        &self,
        offset: f32,
    ) -> Result<(NominalState, [[f32; 4]; 2]), ModelError> {
        if !offset.is_finite() || offset < 0. || offset > self.dt {
            return Err(ModelError::InvalidEpoch);
        }
        let beta = offset * offset / (2. * self.dt);
        let delta = core::array::from_fn(|i| (offset - beta) * self.k0[i] + beta * self.k1[i]);
        advance(&self.start, delta)
    }

    /// Same two stages as the accepted state, integrated transverse velocity then turn.
    pub fn integrated_constraints(&self, geometry: &Geometry) -> Model<4> {
        let m0 = measurement::constraints(&self.start, self.input, geometry);
        let m1 = measurement::constraints(&self.euler, self.input, geometry);
        let mut result = Model::zero();
        for row in 0..4 {
            result.value[row] =
                (0.5 * self.dt * (m0.value[row] as f32 + m1.value[row] as f32)) as f64;
        }
        for col in 0..27 {
            let (_, _, de, _) = self.direction(col);
            let stage_error = self.euler.project(&de);
            for r in 0..4 {
                let h1 = (0..21).map(|i| m1.h[r][i] * stage_error[i]).sum::<f32>();
                if col < 21 {
                    result.h[r][col] = 0.5 * self.dt * (m0.h[r][col] + h1);
                } else {
                    let u = col - 21;
                    result.d[r][u] = 0.5 * self.dt * (m0.d[r][u] + h1 + m1.d[r][u]);
                }
            }
        }
        result
    }

    /// Antenna position/velocity transported to interval-start errors, including
    /// the delay derivative of this exact normalized dense map.
    pub fn gnss_at(&self, offset: f32, geometry: &Geometry) -> Result<Model<6>, ModelError> {
        let dense = self.dense(offset)?;
        Ok(self.gnss_from_dense(&dense, geometry))
    }

    /// Transport antenna observations from an already evaluated dense state.
    /// The supplied dense state must come from this physical prediction.
    pub fn gnss_from_dense(&self, dense: &DensePrediction, geometry: &Geometry) -> Model<6> {
        let instantaneous = measurement::gnss(&dense.state, self.input, geometry);
        let mut result = Model::zero();
        result.value = instantaneous.value;
        for r in 0..6 {
            for c in 0..21 {
                result.h[r][c] = (0..21)
                    .map(|k| instantaneous.h[r][k] * dense.transition[k][c])
                    .sum();
            }
            result.h[r][18] -= (0..21)
                .map(|k| instantaneous.h[r][k] * dense.time_derivative[k])
                .sum::<f32>();
            for c in 0..6 {
                result.d[r][c] = instantaneous.d[r][c]
                    + (0..21)
                        .map(|k| instantaneous.h[r][k] * dense.input_jacobian[k][c])
                        .sum::<f32>();
            }
        }
        result
    }

    fn direction(&self, column: usize) -> ([f32; 23], [f32; 23], [f32; 23], [f32; 23]) {
        let mut e = [0.; 21];
        let mut noise = [0.; 6];
        if column < 21 {
            e[column] = 1.;
        } else {
            noise[column - 21] = 1.;
        }
        let d0 = self.start.lift(&e);
        let dk0 = self.derivative_start.apply(&d0, noise);
        let dr = core::array::from_fn(|i| d0[i] + self.dt * dk0[i]);
        let de = normalize_direction(self.raw_euler, dr);
        let dk1 = self.derivative_euler.apply(&de, noise);
        (d0, dk0, de, dk1)
    }
}

/// Effective J2 gravity (including centrifugal acceleration once) and its
/// symmetric derivative with respect to global ECEF position.
pub fn gravity(position: [f64; 3]) -> ([f32; 3], Mat3) {
    const MU: f32 = 3.986_004_4e14;
    const A: f32 = 6_378_137.;
    const J2: f32 = 1.082_629_8e-3;
    const OMEGA: f32 = 7.292_115e-5;
    // Global position retains f64 elsewhere. Gravity changes smoothly over
    // sub-metre position quantization, so its local field is evaluated in f32.
    // Unit-vector expressions avoid both r^7/r^9 overflow and large products.
    let x = position.map(|value| value as f32);
    let inverse_radius = 1. / libm::sqrtf(dot(x, x));
    let u = x.map(|value| value * inverse_radius);
    let radial_gravity = MU * inverse_radius * inverse_radius;
    let gradient_scale = radial_gravity * inverse_radius;
    let radius_ratio = A * inverse_radius;
    let beta = 1.5 * J2 * radius_ratio * radius_ratio;
    let z = u[2];
    let d = [1., 1., 3.];
    let omega_squared = OMEGA * OMEGA;
    let g = core::array::from_fn(|i| {
        -radial_gravity * u[i] * (1. + beta * (d[i] - 5. * z * z))
            + if i < 2 { omega_squared * x[i] } else { 0. }
    });
    let gradient = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let delta = if i == j { 1. } else { 0. };
            let j2 = (d[i] - 5. * z * z) * delta + (-5. + 35. * z * z) * u[i] * u[j]
                - 10. * z * ((if i == 2 { u[j] } else { 0. }) + (if j == 2 { u[i] } else { 0. }));
            -gradient_scale * (delta - 3. * u[i] * u[j] + beta * j2)
                + if i == j && i < 2 { omega_squared } else { 0. }
        })
    });
    (g, gradient)
}

/// The continuous 21-coordinate error dynamics A, excluding sampled white noise.
pub fn continuous_transition(state: &NominalState, input: ImuInput) -> ErrorMatrix {
    let mut a = [[0.; 21]; 21];
    let c = state.q_es.matrix();
    let (_, gamma) = gravity(state.x_e.components);
    let force = add(input.specific_force, state.b_f.components);
    let force_e = mat_vec(c, force);
    let omega = skew(EARTH_RATE);
    let sf = skew(force_e);
    for i in 0..3 {
        a[i][3 + i] = 1.;
        for j in 0..3 {
            a[3 + i][j] = gamma[i][j];
            a[3 + i][3 + j] = -2. * omega[i][j];
            a[3 + i][6 + j] = -sf[i][j];
            a[3 + i][9 + j] = c[i][j];
            a[6 + i][6 + j] = -omega[i][j];
            a[6 + i][12 + j] = c[i][j];
        }
    }
    a
}

/// Independent latent sources: accelerometer correction, gyro correction, clock.
pub fn latent_injection() -> [[f32; 7]; 21] {
    let mut g = [[0.; 7]; 21];
    for i in 0..6 {
        g[9 + i][i] = 1.;
    }
    g[18][6] = 1.;
    g
}

#[derive(Clone, Copy, Debug)]
struct DynamicsDerivative {
    gamma: Mat3,
    c: Mat3,
    jc: [[f32; 4]; 3],
    q: [f32; 4],
    w: [f32; 3],
}
impl DynamicsDerivative {
    fn new(state: &NominalState, input: ImuInput) -> (Self, [f32; 23]) {
        let (g, gamma) = gravity(state.x_e.components);
        let f = add(input.specific_force, state.b_f.components);
        let q = state.q_es.quaternion();
        let c = state.q_es.matrix();
        let w = add(input.angular_rate, state.b_omega.components);
        let derivative = Self {
            gamma,
            c,
            jc: rotation_derivative(q, f),
            q,
            w,
        };
        let mut dynamics = [0.; 23];
        let v = state.v_e.components;
        let force = mat_vec(c, f);
        let coriolis = cross(EARTH_RATE, v);
        for i in 0..3 {
            dynamics[i] = v[i];
            dynamics[3 + i] = g[i] + force[i] - 2. * coriolis[i];
        }
        let qw = quaternion_product(q, [0., w[0], w[1], w[2]]);
        let eq = quaternion_product([0., EARTH_RATE[0], EARTH_RATE[1], EARTH_RATE[2]], q);
        for i in 0..4 {
            dynamics[6 + i] = 0.5 * (qw[i] - eq[i]);
        }
        (derivative, dynamics)
    }
    fn apply(&self, d: &[f32; 23], noise: [f32; 6]) -> [f32; 23] {
        let mut out = [0.; 23];
        let gp = mat_vec(self.gamma, [d[0], d[1], d[2]]);
        let cv = cross(EARTH_RATE, [d[3], d[4], d[5]]);
        let df = mat_vec(
            self.c,
            [d[10] + noise[0], d[11] + noise[1], d[12] + noise[2]],
        );
        for i in 0..3 {
            out[i] = d[3 + i];
            out[3 + i] =
                gp[i] - 2. * cv[i] + df[i] + (0..4).map(|j| self.jc[i][j] * d[6 + j]).sum::<f32>();
        }
        let dq = [d[6], d[7], d[8], d[9]];
        let dw = [0., d[13] + noise[3], d[14] + noise[4], d[15] + noise[5]];
        let qdw = quaternion_product(self.q, dw);
        let dqw = quaternion_product(dq, [0., self.w[0], self.w[1], self.w[2]]);
        let eq = quaternion_product([0., EARTH_RATE[0], EARTH_RATE[1], EARTH_RATE[2]], dq);
        for i in 0..4 {
            out[6 + i] = 0.5 * (qdw[i] + dqw[i] - eq[i]);
        }
        out
    }
}

fn advance(
    state: &NominalState,
    delta: [f32; 23],
) -> Result<(NominalState, [[f32; 4]; 2]), ModelError> {
    let mut next = *state;
    for i in 0..3 {
        next.x_e.components[i] += delta[i] as f64;
        next.v_e.components[i] += delta[3 + i];
        next.b_f.components[i] += delta[10 + i];
        next.b_omega.components[i] += delta[13 + i];
    }
    let q = state.q_es.quaternion();
    let m = state.q_cs.quaternion();
    let qr = core::array::from_fn(|i| q[i] + delta[6 + i]);
    let mr = core::array::from_fn(|i| m[i] + delta[16 + i]);
    next.q_es = Rotation::new(qr).ok_or(ModelError::InvalidState)?;
    next.q_cs = Rotation::new(mr).ok_or(ModelError::InvalidState)?;
    next.delay_s += delta[20];
    next.height_m += delta[21];
    next.rear_distance_m += delta[22];
    next.validate()?;
    Ok((next, [qr, mr]))
}
fn normalize_direction(raw: [[f32; 4]; 2], mut d: [f32; 23]) -> [f32; 23] {
    for (block, base) in [6, 16].into_iter().enumerate() {
        let dq =
            normalization_derivative(raw[block], [d[base], d[base + 1], d[base + 2], d[base + 3]]);
        d[base..base + 4].copy_from_slice(&dq);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gravity_is_effective_and_symmetric() {
        let (g, j) = gravity([6_378_137., 0., 0.]);
        assert!((g[0] + 9.780_28).abs() < 0.001);
        for i in 0..3 {
            for k in 0..3 {
                assert!((j[i][k] - j[k][i]).abs() < 1e-12);
            }
        }
    }
    #[test]
    fn earth_fixed_sensor_does_not_acquire_relative_rate() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[6] = 1.;
        values[16] = 1.;
        let state = NominalState::from_array(values).unwrap();
        let (g, _) = gravity(state.x_e.components);
        let input = ImuInput {
            specific_force: g.map(|x| -x),
            angular_rate: EARTH_RATE,
        };
        let pred = Prediction::new(&state, input, 0.01).unwrap();
        assert!(pred.end.v_e.components.iter().all(|x| x.abs() < 1e-7));
        assert_eq!(pred.end.q_es, state.q_es);
        assert_eq!(pred.end.q_cs, state.q_cs);
    }
}
