//! ECEF strapdown mechanization and the exact analytic derivative of Heun RK2.
//!
//! The one physical interval mean is held in both stages. Directional evaluation
//! of the sparse stored-coordinate derivatives avoids storing 23-by-23 ambient
//! matrices. This is analytic linear algebra, not numerical differentiation.

use super::math::*;
use super::measurement::{self, Geometry, Model};
use super::state::{ErrorMatrix, ErrorState, InputJacobian, ModelError, NominalState};

// Only position, velocity and the sensor quaternion have continuous dynamics.
// Calibration, mounting and geometry coordinates remain constant in this map.
type StoredDerivative = [f32; 10];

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
    k0: StoredDerivative,
    k1: StoredDerivative,
    euler_normalization: QuaternionNormalization,
    end_normalization: QuaternionNormalization,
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
        let (end, raw_end) = advance(state, delta)?;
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
            euler_normalization: QuaternionNormalization::new(raw_euler),
            end_normalization: QuaternionNormalization::new(raw_end),
        };
        let d = p.linearize_at(dt, end, &p.end_normalization);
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
        if offset == self.dt {
            let mut time_derivative = [0.; 21];
            time_derivative[..9].copy_from_slice(&project_dynamics(
                &self.end,
                &self.end_normalization,
                self.k1,
            ));
            return Ok(DensePrediction {
                state: self.end,
                transition: self.transition,
                input_jacobian: self.input_jacobian,
                time_derivative,
            });
        }
        let (state, raw) = self.state_and_normalization_at(offset)?;
        Ok(self.linearize_at(offset, state, &QuaternionNormalization::new(raw)))
    }

    fn linearize_at(
        &self,
        offset: f32,
        state: NominalState,
        normalization: &QuaternionNormalization,
    ) -> DensePrediction {
        let beta = if offset == self.dt {
            0.5 * self.dt
        } else {
            offset * offset / (2. * self.dt)
        };
        let mut transition =
            core::array::from_fn(|r| core::array::from_fn(|c| if r == c { 1. } else { 0. }));
        let mut input_jacobian = [[0.; 6]; 21];
        // The first fifteen state coordinates cover every dynamic direction.
        // Mounting/clock/geometry have exact identity propagation. Measured
        // force/rate enter only through their sum with the six corrections, so
        // their dynamic derivatives equal those six state columns.
        for col in 0..15 {
            let (d0, dk0, de) = self.euler_direction(col);
            let dk1 = self.derivative_euler.apply(&de);
            let dr = core::array::from_fn(|i| d0[i] + (offset - beta) * dk0[i] + beta * dk1[i]);
            let tangent = project_dynamics(&state, normalization, dr);
            for r in 0..9 {
                transition[r][col] = tangent[r];
                if col >= 9 {
                    input_jacobian[r][col - 9] = tangent[r];
                }
            }
        }
        let fraction = offset / self.dt;
        let derivative =
            core::array::from_fn(|i| (1. - fraction) * self.k0[i] + fraction * self.k1[i]);
        let mut time_derivative = [0.; 21];
        time_derivative[..9].copy_from_slice(&project_dynamics(&state, normalization, derivative));
        DensePrediction {
            state,
            transition,
            input_jacobian,
            time_derivative,
        }
    }

    /// Dense nominal trajectory without derivative work, for quadrature nodes.
    pub fn state_at(&self, offset: f32) -> Result<NominalState, ModelError> {
        if offset == 0. {
            return Ok(self.start);
        }
        if offset == self.dt {
            return Ok(self.end);
        }
        self.state_and_normalization_at(offset)
            .map(|(state, _)| state)
    }

    fn state_and_normalization_at(
        &self,
        offset: f32,
    ) -> Result<(NominalState, [f32; 4]), ModelError> {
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
        for col in 0..15 {
            let (_, _, de) = self.euler_direction(col);
            let stage_error = self.euler.project(&de);
            for r in 0..4 {
                let h1 = (0..9).map(|i| m1.h[r][i] * stage_error[i]).sum::<f32>()
                    + if col >= 9 { m1.h[r][col] } else { 0. };
                result.h[r][col] = 0.5 * self.dt * (m0.h[r][col] + h1);
            }
        }
        for r in 0..4 {
            for col in 15..21 {
                result.h[r][col] = 0.5 * self.dt * (m0.h[r][col] + m1.h[r][col]);
            }
            result.d[r].copy_from_slice(&result.h[r][9..15]);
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

    fn euler_direction(&self, column: usize) -> ([f32; 23], StoredDerivative, [f32; 23]) {
        let mut e = [0.; 21];
        e[column] = 1.;
        let d0 = self.start.lift(&e);
        let dk0 = self.derivative_start.apply(&d0);
        let mut de = d0;
        for i in 0..10 {
            de[i] += self.dt * dk0[i];
        }
        let dq = self.euler_normalization.apply([de[6], de[7], de[8], de[9]]);
        de[6..10].copy_from_slice(&dq);
        (d0, dk0, de)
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
    let inverse_radius = 1. / crate::float::sqrtf(dot(x, x));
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
    fn new(state: &NominalState, input: ImuInput) -> (Self, StoredDerivative) {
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
        let mut dynamics = [0.; 10];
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
    fn apply(&self, d: &[f32; 23]) -> StoredDerivative {
        let mut out = [0.; 10];
        let gp = mat_vec(self.gamma, [d[0], d[1], d[2]]);
        let cv = cross(EARTH_RATE, [d[3], d[4], d[5]]);
        let df = mat_vec(self.c, [d[10], d[11], d[12]]);
        for i in 0..3 {
            out[i] = d[3 + i];
            out[3 + i] =
                gp[i] - 2. * cv[i] + df[i] + (0..4).map(|j| self.jc[i][j] * d[6 + j]).sum::<f32>();
        }
        let dq = [d[6], d[7], d[8], d[9]];
        let dw = [0., d[13], d[14], d[15]];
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
    delta: StoredDerivative,
) -> Result<(NominalState, [f32; 4]), ModelError> {
    let mut next = *state;
    for i in 0..3 {
        next.x_e.components[i] += delta[i] as f64;
        next.v_e.components[i] += delta[3 + i];
    }
    let q = state.q_es.quaternion();
    let qr = core::array::from_fn(|i| q[i] + delta[6 + i]);
    next.q_es = Rotation::new(qr).ok_or(ModelError::InvalidState)?;
    next.validate()?;
    Ok((next, qr))
}
fn project_dynamics(
    state: &NominalState,
    normalization: &QuaternionNormalization,
    d: StoredDerivative,
) -> [f32; 9] {
    let dq = normalization.apply([d[6], d[7], d[8], d[9]]);
    let attitude = left_project(state.q_es.quaternion(), dq);
    [
        d[0],
        d[1],
        d[2],
        d[3],
        d[4],
        d[5],
        attitude[0],
        attitude[1],
        attitude[2],
    ]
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

    #[test]
    fn prediction_preserves_calibration_and_uses_the_accepted_endpoint() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[6..10].copy_from_slice(&[0.8, 0.2, -0.3, 0.4]);
        values[10..16].copy_from_slice(&[0.1, -0.2, 0.3, 0.001, -0.002, 0.003]);
        values[16..20].copy_from_slice(&[0.1, 0.3, 0.7, -0.4]);
        values[20..23].copy_from_slice(&[0.03, 1.7, 2.3]);
        let state = NominalState::from_array(values).unwrap();
        let prediction = Prediction::new(
            &state,
            ImuInput {
                specific_force: [0.4, -1.2, -9.2],
                angular_rate: [0.2, -0.1, 0.3],
            },
            0.007,
        )
        .unwrap();
        for at in [
            prediction.euler,
            prediction.end,
            prediction.state_at(0.003).unwrap(),
        ] {
            assert_eq!(&at.to_array()[10..], &state.to_array()[10..]);
        }
        let endpoint = prediction.dense(prediction.dt).unwrap();
        assert_eq!(endpoint.state.to_array(), prediction.end.to_array());
        assert_eq!(endpoint.transition, prediction.transition);
        assert_eq!(endpoint.input_jacobian, prediction.input_jacobian);
        for r in 9..21 {
            for c in 0..21 {
                assert_eq!(prediction.transition[r][c], if r == c { 1. } else { 0. });
            }
            assert_eq!(prediction.input_jacobian[r], [0.; 6]);
        }
    }
}
