//! ECEF strapdown mechanization and the exact analytic derivative of Heun RK2.
//!
//! The one physical interval mean is held in both stages. Directional evaluation
//! of the sparse stored-coordinate derivatives avoids storing 23-by-23 ambient
//! matrices. This is analytic linear algebra, not numerical differentiation.

use super::math::*;
use super::measurement::{self, Geometry, Model};
use super::state::{
    ErrorMatrix, ErrorState, InputJacobian, ModelError, NominalState, StoredDirection,
};
use stack_algebra::{MatrixRead, MatrixWrite, Quaternion};

// Only position, velocity and the sensor quaternion have continuous dynamics.
// Calibration, mounting and geometry coordinates remain constant in this map.
type StoredDerivative = Vector<10>;

// Only these rows and columns contain computed coefficients. The final
// twelve transition rows are identity; the sampled input Jacobian is the
// accelerometer/gyro correction subset of this same block.
type DynamicJacobian = Matrix<9, 15>;

fn full_transition(dynamic: &DynamicJacobian) -> ErrorMatrix {
    let mut transition = ErrorMatrix::eye();
    transition.block_mut_at::<9, 15, 0, 0>().copy_from(dynamic);
    transition
}

fn full_input_jacobian(dynamic: &DynamicJacobian) -> InputJacobian {
    let mut input = InputJacobian::zeros();
    input
        .block_mut_at::<9, 6, 0, 0>()
        .copy_from(&dynamic.block_at::<9, 6, 0, 9>());
    input
}

/// Fixed-calibrated interval means in sensor axes, SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuInput {
    pub specific_force: Vector3<Sensor>,
    pub angular_rate: Vector3<Sensor>,
}
impl ImuInput {
    pub fn is_finite(&self) -> bool {
        self.specific_force.is_finite() && self.angular_rate.is_finite()
    }
}

/// State and derivatives at an offset within the same physical input aperture.
#[derive(Clone, Copy, Debug)]
pub struct DensePrediction {
    pub state: NominalState,
    dynamic: DynamicJacobian,
    /// Tangent representation J_minus times the stored-coordinate time derivative.
    pub time_derivative: ErrorState,
}

impl DensePrediction {
    /// Full local-error transition, materialized for inspection.
    pub fn transition(&self) -> ErrorMatrix {
        full_transition(&self.dynamic)
    }

    /// Full sampled-input Jacobian, materialized for inspection.
    pub fn input_jacobian(&self) -> InputJacobian {
        full_input_jacobian(&self.dynamic)
    }
}

/// One two-stage prediction; no history or independent copies of sample noise.
#[derive(Clone, Copy, Debug)]
pub struct Prediction {
    pub start: NominalState,
    pub euler: NominalState,
    pub end: NominalState,
    dynamic: DynamicJacobian,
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
        let delta = Vector::from_fn(|i, _| 0.5 * dt * (k0[i] + k1[i]));
        let (end, raw_end) = advance(state, delta)?;
        let mut p = Self {
            start: *state,
            euler,
            end,
            derivative_start,
            derivative_euler,
            dynamic: Matrix::zeros(),
            input,
            dt,
            k0,
            k1,
            euler_normalization: QuaternionNormalization::new(raw_euler)
                .ok_or(ModelError::InvalidState)?,
            end_normalization: QuaternionNormalization::new(raw_end)
                .ok_or(ModelError::InvalidState)?,
        };
        p.dynamic = p.dynamic_at(dt, &end, &p.end_normalization);
        if !p.dynamic.iter().all(|x| x.is_finite()) {
            return Err(ModelError::InvalidState);
        }
        Ok(p)
    }

    /// Full local-error transition, materialized for inspection.
    pub fn transition(&self) -> ErrorMatrix {
        full_transition(&self.dynamic)
    }

    /// Full sampled-input Jacobian, materialized for inspection.
    pub fn input_jacobian(&self) -> InputJacobian {
        full_input_jacobian(&self.dynamic)
    }

    pub(crate) fn dynamic_transition(&self) -> &DynamicJacobian {
        &self.dynamic
    }

    pub(crate) fn dynamic_input(&self) -> impl MatrixRead<9, 6, f32> + '_ {
        self.dynamic.block_at::<9, 6, 0, 9>()
    }

    pub fn dense(&self, offset: f32) -> Result<DensePrediction, ModelError> {
        if offset == self.dt {
            let mut time_derivative = ErrorState::zeros();
            *time_derivative.segment_mut_at::<9, 0>() =
                project_dynamics(&self.end, &self.end_normalization, self.k1);
            return Ok(DensePrediction {
                state: self.end,
                dynamic: self.dynamic,
                time_derivative,
            });
        }
        let (state, raw) = self.state_and_normalization_at(offset)?;
        let normalization = QuaternionNormalization::new(raw).ok_or(ModelError::InvalidState)?;
        Ok(self.linearize_at(offset, state, &normalization))
    }

    fn dynamic_at(
        &self,
        offset: f32,
        state: &NominalState,
        normalization: &QuaternionNormalization,
    ) -> DynamicJacobian {
        let beta = if offset == self.dt {
            0.5 * self.dt
        } else {
            offset * offset / (2. * self.dt)
        };
        let mut dynamic = DynamicJacobian::zeros();
        // The first fifteen coordinates cover every dynamic direction. Inputs
        // enter through their sum with the six correction coordinates.
        for col in 0..15 {
            let (d0, dk0, de) = self.euler_direction(col);
            let dk1 = self.derivative_euler.apply(&de);
            let dr = Vector::from_fn(|i, _| d0[i] + (offset - beta) * dk0[i] + beta * dk1[i]);
            let tangent = project_dynamics(state, normalization, dr);
            for r in 0..9 {
                dynamic[(r, col)] = tangent[r];
            }
        }
        dynamic
    }

    fn linearize_at(
        &self,
        offset: f32,
        state: NominalState,
        normalization: &QuaternionNormalization,
    ) -> DensePrediction {
        let dynamic = self.dynamic_at(offset, &state, normalization);
        let fraction = offset / self.dt;
        let derivative =
            Vector::from_fn(|i, _| (1. - fraction) * self.k0[i] + fraction * self.k1[i]);
        let mut time_derivative = ErrorState::zeros();
        *time_derivative.segment_mut_at::<9, 0>() =
            project_dynamics(&state, normalization, derivative);
        DensePrediction {
            state,
            dynamic,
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
    ) -> Result<(NominalState, Quaternion), ModelError> {
        if !offset.is_finite() || offset < 0. || offset > self.dt {
            return Err(ModelError::InvalidEpoch);
        }
        let beta = offset * offset / (2. * self.dt);
        let delta = Vector::from_fn(|i, _| (offset - beta) * self.k0[i] + beta * self.k1[i]);
        advance(&self.start, delta)
    }

    /// Same two stages as the accepted state, integrated transverse velocity then turn.
    pub fn integrated_constraints(&self, geometry: &Geometry) -> Model<4> {
        self.integrated_constraints_selected(geometry, true, true)
    }

    pub(crate) fn integrated_constraints_selected(
        &self,
        geometry: &Geometry,
        rear_axle: bool,
        gyro_turn: bool,
    ) -> Model<4> {
        let m0 = measurement::constraints_selected(
            &self.start,
            self.input,
            geometry,
            rear_axle,
            gyro_turn,
        );
        let m1 = measurement::constraints_selected(
            &self.euler,
            self.input,
            geometry,
            rear_axle,
            gyro_turn,
        );
        let active = [rear_axle, rear_axle, gyro_turn, gyro_turn];
        let mut result = Model::zero();
        for row in 0..4 {
            if !active[row] {
                continue;
            }
            result.value[row] =
                (0.5 * self.dt * (m0.value[row] as f32 + m1.value[row] as f32)) as f64;
        }
        for col in 0..15 {
            let (_, _, de) = self.euler_direction(col);
            let stage_error = self.euler.project(&de);
            for r in 0..4 {
                if !active[r] {
                    continue;
                }
                let h1 = (0..9).map(|i| m1.h[(r, i)] * stage_error[i]).sum::<f32>()
                    + if col >= 9 { m1.h[(r, col)] } else { 0. };
                result.h[(r, col)] = 0.5 * self.dt * (m0.h[(r, col)] + h1);
            }
        }
        for r in 0..4 {
            if !active[r] {
                continue;
            }
            for col in 15..21 {
                result.h[(r, col)] = 0.5 * self.dt * (m0.h[(r, col)] + m1.h[(r, col)]);
            }
            for col in 0..6 {
                result.d[(r, col)] = result.h[(r, 9 + col)];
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
        Self::transport_gnss(dense, &instantaneous)
    }

    /// Transport an already evaluated instantaneous observation.
    pub(crate) fn transport_gnss(dense: &DensePrediction, instantaneous: &Model<6>) -> Model<6> {
        let mut result = Model::zero();
        result.value = instantaneous.value;
        // H * Phi uses only the nine dynamic rows plus the unchanged
        // calibration/geometry rows. The sampled-input product is exactly
        // columns 9..15 of the dynamic product, before the identity terms.
        instantaneous.h.block_at::<6, 9, 0, 0>().mul_into(
            &dense.dynamic,
            &mut result.h.block_mut_at::<6, 15, 0, 0>(),
        );
        result.d.copy_from(&result.h.block_at::<6, 6, 0, 9>());
        result.d += instantaneous.d;
        for column in 9..21 {
            for row in 0..6 {
                result.h[(row, column)] += instantaneous.h[(row, column)];
            }
        }
        let delay_derivative = instantaneous.h.matvec(&dense.time_derivative);
        for r in 0..6 {
            result.h[(r, 18)] -= delay_derivative[r];
        }
        result
    }

    fn euler_direction(
        &self,
        column: usize,
    ) -> (StoredDirection, StoredDerivative, StoredDirection) {
        let mut e = Vector::zeros();
        e[column] = 1.;
        let d0 = self.start.lift(&e);
        let dk0 = self.derivative_start.apply(&d0);
        let mut de = d0;
        for i in 0..10 {
            de[i] += self.dt * dk0[i];
        }
        let dq = self
            .euler_normalization
            .apply(Quaternion::from_coefficients(*de.segment_at::<4, 6>()));
        *de.segment_mut_at::<4, 6>() = dq.into_coefficients();
        (d0, dk0, de)
    }
}

/// Effective J2 gravity (including centrifugal acceleration once) and its
/// symmetric derivative with respect to global ECEF position.
pub fn gravity(position: Position<Ecef>) -> (Vector3<Ecef>, Mat3) {
    const MU: f32 = 3.986_004_4e14;
    const A: f32 = 6_378_137.;
    const J2: f32 = 1.082_629_8e-3;
    const OMEGA: f32 = 7.292_115e-5;
    // Position remains f64; this smooth local field uses normalized f32 values.
    let x: Vector<3> = position.into_vector().cast();
    let inverse_radius = 1. / crate::float::sqrtf(x.dot(&x));
    let u = x * inverse_radius;
    let radial_gravity = MU * inverse_radius * inverse_radius;
    let gradient_scale = radial_gravity * inverse_radius;
    let radius_ratio = A * inverse_radius;
    let beta = 1.5 * J2 * radius_ratio * radius_ratio;
    let z = u.z;
    let d = Vector::from_array([1., 1., 3.]);
    let omega_squared = OMEGA * OMEGA;
    let g = Vector::from_fn(|i, _| {
        -radial_gravity * u[i] * (1. + beta * (d[i] - 5. * z * z))
            + if i < 2 { omega_squared * x[i] } else { 0. }
    });
    let gradient = Matrix::from_fn(|i, j| {
        let delta = if i == j { 1. } else { 0. };
        let j2 = (d[i] - 5. * z * z) * delta + (-5. + 35. * z * z) * u[i] * u[j]
            - 10. * z * ((if i == 2 { u[j] } else { 0. }) + (if j == 2 { u[i] } else { 0. }));
        -gradient_scale * (delta - 3. * u[i] * u[j] + beta * j2)
            + if i == j && i < 2 { omega_squared } else { 0. }
    });
    (Vector3::from_vector(g), gradient)
}

/// The continuous 21-coordinate error dynamics A, excluding sampled white noise.
pub fn continuous_transition(state: &NominalState, input: ImuInput) -> ErrorMatrix {
    let mut a = ErrorMatrix::zeros();
    let c = state.q_es.to_rotation_matrix();
    let (_, gamma) = gravity(state.x_e);
    let force_e = c * (input.specific_force + state.b_f);
    let omega = skew(EARTH_RATE.as_vector());
    a.block_mut_at::<3, 3, 0, 3>()
        .copy_from(&Matrix::<3, 3>::eye());
    a.block_mut_at::<3, 3, 3, 0>().copy_from(&gamma);
    a.block_mut_at::<3, 3, 3, 3>().copy_from(&(omega * -2.));
    a.block_mut_at::<3, 3, 3, 6>()
        .copy_from(&(-skew(force_e.as_vector())));
    a.block_mut_at::<3, 3, 3, 9>().copy_from(c.as_matrix());
    a.block_mut_at::<3, 3, 6, 6>().copy_from(&(-omega));
    a.block_mut_at::<3, 3, 6, 12>().copy_from(c.as_matrix());
    a
}

/// Independent latent sources: accelerometer correction, gyro correction, clock.
pub fn latent_injection() -> Matrix<21, 7> {
    let mut injection = Matrix::<21, 7>::zeros();
    injection
        .block_mut_at::<6, 6, 9, 0>()
        .copy_from(&Matrix::<6, 6>::eye());
    *injection.at_mut::<18, 6>() = 1.;
    injection
}

#[derive(Clone, Copy, Debug)]
struct DynamicsDerivative {
    gamma: Mat3,
    c: Mat3,
    jc: Matrix<3, 4>,
    q: Quaternion,
    w: Vector3<Sensor>,
}
impl DynamicsDerivative {
    fn new(state: &NominalState, input: ImuInput) -> (Self, StoredDerivative) {
        let (g, gamma) = gravity(state.x_e);
        let f = input.specific_force + state.b_f;
        let q = state.q_es.quaternion();
        let c = state.q_es.matrix();
        let w = input.angular_rate + state.b_omega;
        let derivative = Self {
            gamma,
            c,
            jc: rotation_derivative(q, f.as_vector()),
            q,
            w,
        };
        let mut dynamics = StoredDerivative::zeros();
        let force = Vector3::<Ecef>::from_vector(c * f.into_vector());
        let acceleration = g + force - EARTH_RATE.cross(&state.v_e) * 2.;
        *dynamics.segment_mut_at::<3, 0>() = *state.v_e.as_vector();
        *dynamics.segment_mut_at::<3, 3>() = *acceleration.as_vector();
        let qw = q * Quaternion::new(0., w.x, w.y, w.z);
        let eq = Quaternion::new(0., EARTH_RATE.x, EARTH_RATE.y, EARTH_RATE.z) * q;
        *dynamics.segment_mut_at::<4, 6>() = ((qw - eq) * 0.5).into_coefficients();
        (derivative, dynamics)
    }
    fn apply(&self, d: &StoredDirection) -> StoredDerivative {
        let mut out = StoredDerivative::zeros();
        // Small values keep these fixed-size products inlined in Cortex-M builds.
        let position = *d.segment_at::<3, 0>();
        let velocity = *d.segment_at::<3, 3>();
        let attitude = *d.segment_at::<4, 6>();
        let force = *d.segment_at::<3, 10>();
        let acceleration = self.gamma * position - EARTH_RATE.as_vector().cross(&velocity) * 2.
            + self.c * force
            + self.jc * attitude;
        *out.segment_mut_at::<3, 0>() = velocity;
        *out.segment_mut_at::<3, 3>() = acceleration;
        let dq = Quaternion::from_coefficients(attitude);
        let dw = Quaternion::new(0., d[13], d[14], d[15]);
        let qdw = self.q * dw;
        let dqw = dq * Quaternion::new(0., self.w.x, self.w.y, self.w.z);
        let eq = Quaternion::new(0., EARTH_RATE.x, EARTH_RATE.y, EARTH_RATE.z) * dq;
        *out.segment_mut_at::<4, 6>() = ((qdw + dqw - eq) * 0.5).into_coefficients();
        out
    }
}

fn advance(
    state: &NominalState,
    delta: StoredDerivative,
) -> Result<(NominalState, Quaternion), ModelError> {
    let mut next = *state;
    next.x_e += Vector3::from_vector(delta.segment_at::<3, 0>().cast());
    next.v_e += Vector3::from_vector(*delta.segment_at::<3, 3>());
    let qr = state.q_es.quaternion() + Quaternion::from_coefficients(*delta.segment_at::<4, 6>());
    next.q_es = Rotation::from_quaternion(qr).ok_or(ModelError::InvalidState)?;
    next.validate()?;
    Ok((next, qr))
}
fn project_dynamics(
    state: &NominalState,
    normalization: &QuaternionNormalization,
    direction: StoredDerivative,
) -> Vector<9> {
    let mut projected = Vector::<9>::zeros();
    *projected.segment_mut_at::<6, 0>() = *direction.segment_at::<6, 0>();
    let attitude = normalization.apply(Quaternion::from_coefficients(
        *direction.segment_at::<4, 6>(),
    ));
    *projected.segment_mut_at::<3, 6>() = left_project(state.q_es.quaternion(), attitude);
    projected
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gravity_is_effective_and_symmetric() {
        let (g, j) = gravity(Position::new(6_378_137., 0., 0.));
        assert!((g.x + 9.780_28).abs() < 0.001);
        for i in 0..3 {
            for k in 0..3 {
                assert!((j[(i, k)] - j[(k, i)]).abs() < 1e-12);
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
        let (g, _) = gravity(state.x_e);
        let input = ImuInput {
            specific_force: state.q_es.inverse() * -g,
            angular_rate: state.q_es.inverse() * EARTH_RATE,
        };
        let pred = Prediction::new(&state, input, 0.01).unwrap();
        assert!(pred.end.v_e.as_vector().iter().all(|x| x.abs() < 1e-7));
        assert_eq!(pred.end.q_es, state.q_es);
        assert_eq!(pred.end.q_cs, state.q_cs);
    }
    #[test]
    fn compact_gnss_transport_matches_full_matrix_products() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[3..6].copy_from_slice(&[8., -2., 1.]);
        values[6..10].copy_from_slice(&[0.8, 0.2, -0.3, 0.4]);
        values[16..20].copy_from_slice(&[0.1, 0.3, 0.7, -0.4]);
        values[21] = 1.7;
        values[22] = 2.3;
        let state = NominalState::from_array(values).unwrap();
        let prediction = Prediction::new(
            &state,
            ImuInput {
                specific_force: Vector3::new(0.4, -1.2, -9.2),
                angular_rate: Vector3::new(0.2, -0.1, 0.3),
            },
            0.01,
        )
        .unwrap();
        for offset in [0., 0.0037, prediction.dt] {
            let dense = prediction.dense(offset).unwrap();
            let instantaneous =
                measurement::gnss(&dense.state, prediction.input, &Geometry::default());
            let actual = Prediction::transport_gnss(&dense, &instantaneous);
            let mut expected_h = instantaneous.h * dense.transition();
            let expected_d = instantaneous.h * dense.input_jacobian() + instantaneous.d;
            let time = instantaneous.h * dense.time_derivative;
            for row in 0..6 {
                expected_h[(row, 18)] -= time[row];
            }
            assert_eq!(actual.value, instantaneous.value);
            for (a, b) in actual.h.iter().zip(expected_h.iter()) {
                assert!((a - b).abs() <= 2e-6 + 4e-6 * b.abs());
            }
            for (a, b) in actual.d.iter().zip(expected_d.iter()) {
                assert!((a - b).abs() <= 2e-8 + 4e-6 * b.abs());
            }
        }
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
                specific_force: Vector3::from_array([0.4, -1.2, -9.2]),
                angular_rate: Vector3::from_array([0.2, -0.1, 0.3]),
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
        let transition = prediction.transition();
        let input_jacobian = prediction.input_jacobian();
        assert_eq!(endpoint.transition(), transition);
        assert_eq!(endpoint.input_jacobian(), input_jacobian);
        for r in 9..21 {
            for c in 0..21 {
                assert_eq!(transition[(r, c)], if r == c { 1. } else { 0. });
            }
            for c in 0..6 {
                assert_eq!(input_jacobian[(r, c)], 0.);
            }
        }
    }
}
