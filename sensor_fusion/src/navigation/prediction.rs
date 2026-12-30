//! ECEF strapdown mechanization and the exact analytic derivative of Heun RK2.
//!
//! The one physical interval mean is held in both stages. Directional evaluation
//! of the sparse stored-coordinate derivatives avoids storing 23-by-23 ambient
//! matrices. This is analytic linear algebra, not numerical differentiation.

use super::geodetic::{EARTH_RATE, Ecef, Mat3, Position, Sensor};
use super::measurement::{self, Geometry, Model};
use super::state::{
    ErrorMatrix, ErrorState, InputJacobian, ModelError, NominalState, StoredDirection,
};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)] // Tests or unified dependencies can also link std.
use stack_algebra::Float as _;
use stack_algebra::robotics::{
    QuaternionNormalization, Rotation, Vector3, left_lift, left_project, rotation_derivative, skew,
};
use stack_algebra::{Factor, Matrix, MatrixWrite, Quaternion, Vector, vector};

// Only position, velocity and the sensor quaternion have continuous dynamics.
// Calibration, mounting and geometry coordinates remain constant in this map.
type StoredDerivative = Vector<10>;

// Heun RK2 structural zeros, not a magnitude threshold. Position has no
// gyro-correction derivative: its second-stage velocity depends on the
// first-stage acceleration, not the second-stage attitude. Attitude depends
// only on the initial attitude and gyro correction. The remaining twelve
// state rows are identity. The input Jacobian reuses correction columns.
#[derive(Clone, Copy, Debug)]
struct DynamicJacobian {
    position: Matrix<3, 12>,
    velocity: Matrix<3, 15>,
    // First three columns are attitude; last three are gyro correction.
    attitude: Matrix<3, 6>,
}

impl DynamicJacobian {
    fn zero() -> Self {
        Self {
            position: Matrix::zeros(),
            velocity: Matrix::zeros(),
            attitude: Matrix::zeros(),
        }
    }

    fn attitude_column(column: usize) -> Option<usize> {
        match column {
            6..=8 => Some(column - 6),
            12..=14 => Some(column - 9),
            _ => None,
        }
    }

    fn set_column(&mut self, column: usize, tangent: &Vector<9>) {
        for row in 0..3 {
            if column < 12 {
                self.position[(row, column)] = tangent[row];
            }
            self.velocity[(row, column)] = tangent[3 + row];
            if let Some(packed) = Self::attitude_column(column) {
                self.attitude[(row, packed)] = tangent[6 + row];
            }
        }
    }

    fn transition(&self) -> ErrorMatrix {
        let mut transition = ErrorMatrix::zeros();
        self.write_transition(|row, column, value| transition[(row, column)] = value);
        transition
    }

    fn write_transition(&self, mut write: impl FnMut(usize, usize, f32)) {
        for row in 0..3 {
            for column in 0..12 {
                write(row, column, self.position[(row, column)]);
            }
            for column in 0..15 {
                write(3 + row, column, self.velocity[(row, column)]);
            }
            for column in 0..3 {
                write(6 + row, 6 + column, self.attitude[(row, column)]);
                write(6 + row, 12 + column, self.attitude[(row, 3 + column)]);
            }
        }
        for axis in 9..21 {
            write(axis, axis, 1.0);
        }
    }

    fn input_jacobian(&self) -> InputJacobian {
        let mut input = InputJacobian::zeros();
        input
            .block_mut_at::<3, 3, 0, 0>()
            .copy_from(&self.position.block_at::<3, 3, 0, 9>());
        input
            .block_mut_at::<3, 6, 3, 0>()
            .copy_from(&self.velocity.block_at::<3, 6, 0, 9>());
        input
            .block_mut_at::<3, 3, 6, 3>()
            .copy_from(&self.attitude.block_at::<3, 3, 0, 3>());
        input
    }

    #[inline]
    fn propagate_white<const C: usize>(&self, white: &Matrix<6, 6>, output: &mut Factor<21, C>) {
        let upper = white.upper_triangular();
        upper.premul_prefix_into(
            &self.position.block_at::<3, 3, 0, 9>(),
            &mut output.block_mut_at::<3, 6, 0, 21>(),
        );
        upper.premul_into(
            &self.velocity.block_at::<3, 6, 0, 9>(),
            &mut output.block_mut_at::<3, 6, 3, 21>(),
        );
        upper.premul_split_into::<3, 3, 3, 3, 6>(
            &self.attitude.block_at::<3, 3, 0, 3>(),
            &mut output.block_mut_at::<3, 6, 6, 21>(),
        );
    }

    // H times the computed part of Phi, in original row/column order.
    // The caller adds the identity rows only after extracting input columns.
    fn premul<const M: usize>(&self, h: &Matrix<M, 21>, output: &mut Matrix<M, 21>) {
        for column in 0..15 {
            let attitude = Self::attitude_column(column);
            for row in 0..M {
                let mut value = 0.0;
                if column < 12 {
                    for k in 0..3 {
                        value += h[(row, k)] * self.position[(k, column)];
                    }
                }
                for k in 0..3 {
                    value += h[(row, 3 + k)] * self.velocity[(k, column)];
                }
                if let Some(packed) = attitude {
                    for k in 0..3 {
                        value += h[(row, 6 + k)] * self.attitude[(k, packed)];
                    }
                }
                output[(row, column)] = value;
            }
        }
    }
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
        self.dynamic.transition()
    }

    /// Full sampled-input Jacobian, materialized for inspection.
    pub fn input_jacobian(&self) -> InputJacobian {
        self.dynamic.input_jacobian()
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
        let Mechanized {
            derivative_start,
            derivative_euler,
            k0,
            k1,
            euler,
            raw_euler,
            end,
            raw_end,
        } = mechanize::<true>(state, input, dt)?;
        let mut p = Self {
            start: *state,
            euler,
            end,
            derivative_start,
            derivative_euler,
            dynamic: DynamicJacobian::zero(),
            input,
            dt,
            k0,
            k1,
            euler_normalization: QuaternionNormalization::new(raw_euler)
                .ok_or(ModelError::InvalidState)?,
            end_normalization: QuaternionNormalization::new(raw_end)
                .ok_or(ModelError::InvalidState)?,
        };
        p.dynamic = p.dynamic_at(dt, &end, &p.end_normalization)?;
        Ok(p)
    }

    /// Full local-error transition, materialized for inspection.
    pub fn transition(&self) -> ErrorMatrix {
        self.dynamic.transition()
    }

    /// Propagate a rectangular covariance through the stored sparse transition
    /// without materializing a second 21-by-21 matrix.
    #[cfg(feature = "schmidt-turn")]
    pub(crate) fn propagate_cross<const C: usize>(
        &self,
        cross: &impl stack_algebra::MatrixRead<21, C, f32>,
    ) -> Matrix<21, C> {
        let mut propagated = Matrix::<21, C>::zeros();
        self.dynamic.write_transition(|row, column, value| {
            for axis in 0..C {
                propagated[(row, axis)] += value * cross.get(column, axis).unwrap();
            }
        });
        propagated
    }

    /// Full sampled-input Jacobian, materialized for inspection.
    pub fn input_jacobian(&self) -> InputJacobian {
        self.dynamic.input_jacobian()
    }

    /// Fill the transition and sampled IMU noise into a zeroed factor.
    pub(crate) fn forecast_factors<const C: usize>(
        &self,
        white: &Matrix<6, 6>,
        output: &mut Factor<21, C>,
    ) {
        self.dynamic
            .write_transition(|row, column, value| output[(row, column)] = value);
        self.dynamic.propagate_white(white, output);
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
        self.linearize_at(offset, state, &normalization)
    }

    fn dynamic_at(
        &self,
        offset: f32,
        state: &NominalState,
        normalization: &QuaternionNormalization,
    ) -> Result<DynamicJacobian, ModelError> {
        let beta = if offset == self.dt {
            0.5 * self.dt
        } else {
            offset * offset / (2. * self.dt)
        };
        let mut dynamic = DynamicJacobian::zero();
        // The first fifteen coordinates cover every dynamic direction. Inputs
        // enter through their sum with the six correction coordinates.
        for col in 0..15 {
            let (d0, dk0, de) = self.euler_direction(col);
            let dk1 = self.derivative_euler.apply(&de, col);
            let dr = Vector::from_fn(|i, _| d0[i] + (offset - beta) * dk0[i] + beta * dk1[i]);
            let tangent = if DynamicJacobian::attitude_column(col).is_some() {
                project_dynamics(state, normalization, dr)
            } else {
                let mut tangent = Vector::<9>::zeros();
                *tangent.segment_mut_at::<6, 0>() = *dr.segment_at::<6, 0>();
                tangent
            };
            if !tangent.iter().all(|x| x.is_finite()) {
                return Err(ModelError::InvalidState);
            }
            debug_assert!(col < 12 || tangent.segment_at::<3, 0>().iter().all(|&x| x == 0.));
            debug_assert!(
                DynamicJacobian::attitude_column(col).is_some()
                    || tangent.segment_at::<3, 6>().iter().all(|&x| x == 0.)
            );
            dynamic.set_column(col, &tangent);
        }
        Ok(dynamic)
    }

    fn linearize_at(
        &self,
        offset: f32,
        state: NominalState,
        normalization: &QuaternionNormalization,
    ) -> Result<DensePrediction, ModelError> {
        let dynamic = self.dynamic_at(offset, &state, normalization)?;
        let fraction = offset / self.dt;
        let derivative =
            Vector::from_fn(|i, _| (1. - fraction) * self.k0[i] + fraction * self.k1[i]);
        let mut time_derivative = ErrorState::zeros();
        *time_derivative.segment_mut_at::<9, 0>() =
            project_dynamics(&state, normalization, derivative);
        Ok(DensePrediction {
            state,
            dynamic,
            time_derivative,
        })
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
            let attitude = if DynamicJacobian::attitude_column(col).is_some() {
                left_project(
                    self.euler.q_es.quaternion(),
                    Quaternion::from_coefficients(*de.segment_at::<4, 6>()),
                )
            } else {
                Vector::zeros()
            };
            for r in 0..4 {
                if !active[r] {
                    continue;
                }
                let mut h1 = 0.0;
                for i in 0..6 {
                    h1 += m1.h[(r, i)] * de[i];
                }
                for i in 0..3 {
                    h1 += m1.h[(r, i + 6)] * attitude[i];
                }
                if col >= 9 {
                    h1 += m1.h[(r, col)];
                }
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

    /// Timestamp-associated antenna position/velocity transported to interval-start
    /// errors. The clock offset enters the local measurement model only.
    pub fn gnss_at(&self, offset: f32, geometry: &Geometry) -> Result<Model<6>, ModelError> {
        let dense = self.dense(offset)?;
        Ok(self.gnss_from_dense(&dense, geometry))
    }

    /// Transport antenna observations from an already evaluated dense state.
    /// The supplied dense state must come from this physical prediction.
    pub fn gnss_from_dense(&self, dense: &DensePrediction, geometry: &Geometry) -> Model<6> {
        let instantaneous = measurement::gnss_at_timestamp(&dense.state, self.input, geometry);
        Self::transport_gnss(dense, &instantaneous)
    }

    /// Transport an already evaluated instantaneous observation.
    pub(crate) fn transport_gnss(dense: &DensePrediction, instantaneous: &Model<6>) -> Model<6> {
        let mut result = Model::zero();
        result.value = instantaneous.value;
        // H * Phi uses only the nine dynamic rows plus the unchanged
        // calibration/geometry rows. The sampled-input product is exactly
        // columns 9..15 of the dynamic product, before the identity terms.
        dense.dynamic.premul(&instantaneous.h, &mut result.h);
        result.d.copy_from(&result.h.block_at::<6, 6, 0, 9>());
        result.d += instantaneous.d;
        for column in 9..21 {
            for row in 0..6 {
                result.h[(row, column)] += instantaneous.h[(row, column)];
            }
        }
        result
    }

    fn euler_direction(
        &self,
        column: usize,
    ) -> (StoredDirection, StoredDerivative, StoredDirection) {
        let mut d0 = StoredDirection::zeros();
        match column {
            0..=5 => d0[column] = 1.0,
            6..=8 => {
                let mut axis = Vector::<3>::zeros();
                axis[column - 6] = 1.0;
                *d0.segment_mut_at::<4, 6>() =
                    left_lift(self.start.q_es.quaternion(), &axis).into_coefficients();
            }
            _ => d0[column + 1] = 1.0,
        }
        let dk0 = self.derivative_start.apply_basis(&d0, column);
        let mut de = d0;
        for i in 0..10 {
            de[i] += self.dt * dk0[i];
        }
        // Neither position, velocity nor accelerometer bias moves attitude.
        if DynamicJacobian::attitude_column(column).is_some() {
            let dq = self
                .euler_normalization
                .apply(Quaternion::from_coefficients(*de.segment_at::<4, 6>()));
            *de.segment_mut_at::<4, 6>() = dq.into_coefficients();
        }
        (d0, dk0, de)
    }
}

/// Effective J2 gravity (including centrifugal acceleration once) and its
/// symmetric derivative with respect to global ECEF position.
pub fn gravity(position: Position<Ecef>) -> (Vector3<Ecef>, Mat3) {
    gravity_field::<true>(position)
}

#[inline]
fn gravity_field<const LINEARIZE: bool>(position: Position<Ecef>) -> (Vector3<Ecef>, Mat3) {
    const MU: f32 = 3.986_004_4e14;
    const A: f32 = 6_378_137.;
    const J2: f32 = 1.082_629_8e-3;
    // Position remains f64; this smooth local field uses normalized f32 values.
    let x: Vector<3> = position.into_vector().cast();
    let inverse_radius = 1. / x.dot(&x).sqrt();
    let u = x * inverse_radius;
    let radial_gravity = MU * inverse_radius * inverse_radius;
    let gradient_scale = radial_gravity * inverse_radius;
    let radius_ratio = A * inverse_radius;
    let beta = 1.5 * J2 * radius_ratio * radius_ratio;
    let z = u.z;
    let d = vector![1.; 1.; 3.];
    let omega_squared = EARTH_RATE.z * EARTH_RATE.z;
    let g = Vector::from_fn(|i, _| {
        -radial_gravity * u[i] * (1. + beta * (d[i] - 5. * z * z))
            + if i < 2 { omega_squared * x[i] } else { 0. }
    });
    let gradient = if LINEARIZE {
        Matrix::from_fn(|i, j| {
            let delta = if i == j { 1. } else { 0. };
            let j2 = (d[i] - 5. * z * z) * delta + (-5. + 35. * z * z) * u[i] * u[j]
                - 10. * z * ((if i == 2 { u[j] } else { 0. }) + (if j == 2 { u[i] } else { 0. }));
            -gradient_scale * (delta - 3. * u[i] * u[j] + beta * j2)
                + if i == j && i < 2 { omega_squared } else { 0. }
        })
    } else {
        Mat3::zeros()
    };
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
    #[inline]
    fn new<const LINEARIZE: bool>(
        state: &NominalState,
        input: ImuInput,
    ) -> (Self, StoredDerivative) {
        let (g, gamma) = gravity_field::<LINEARIZE>(state.x_e);
        let f = input.specific_force + state.b_f;
        let q = state.q_es.quaternion();
        let c = state.q_es.matrix();
        let w = input.angular_rate + state.b_omega;
        let derivative = Self {
            gamma,
            c,
            jc: if LINEARIZE {
                rotation_derivative(q, f.as_vector())
            } else {
                Matrix::zeros()
            },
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
    fn apply_basis(&self, d: &StoredDirection, column: usize) -> StoredDerivative {
        // The first stage starts from a single error coordinate. Its lifted
        // directions occupy one block, including the four quaternion entries.
        let mut out = StoredDerivative::zeros();
        let acceleration = match column {
            0..=2 => Vector::from_fn(|i, _| self.gamma[(i, column)]),
            3..=5 => {
                let velocity = *d.segment_at::<3, 3>();
                *out.segment_mut_at::<3, 0>() = velocity;
                -EARTH_RATE.as_vector().cross(&velocity) * 2.0
            }
            6..=8 => self.jc * *d.segment_at::<4, 6>(),
            9..=11 => Vector::from_fn(|i, _| self.c[(i, column - 9)]),
            _ => Vector::zeros(),
        };
        *out.segment_mut_at::<3, 3>() = acceleration;
        if DynamicJacobian::attitude_column(column).is_some() {
            *out.segment_mut_at::<4, 6>() = self.attitude_derivative(d);
        }
        out
    }

    fn apply(&self, d: &StoredDirection, column: usize) -> StoredDerivative {
        let mut out = StoredDerivative::zeros();
        // Small values keep these fixed-size products inlined in Cortex-M builds.
        let position = *d.segment_at::<3, 0>();
        let velocity = *d.segment_at::<3, 3>();
        let mut acceleration =
            self.gamma * position - EARTH_RATE.as_vector().cross(&velocity) * 2.0;
        if (9..=11).contains(&column) {
            acceleration += Vector::from_fn(|i, _| self.c[(i, column - 9)]);
        }
        if DynamicJacobian::attitude_column(column).is_some() {
            acceleration += self.jc * *d.segment_at::<4, 6>();
            *out.segment_mut_at::<4, 6>() = self.attitude_derivative(d);
        }
        *out.segment_mut_at::<3, 0>() = velocity;
        *out.segment_mut_at::<3, 3>() = acceleration;
        out
    }

    fn attitude_derivative(&self, d: &StoredDirection) -> Vector<4> {
        let dq = Quaternion::from_coefficients(*d.segment_at::<4, 6>());
        let dw = Quaternion::new(0., d[13], d[14], d[15]);
        let qdw = self.q * dw;
        let dqw = dq * Quaternion::new(0., self.w.x, self.w.y, self.w.z);
        let eq = Quaternion::new(0., EARTH_RATE.x, EARTH_RATE.y, EARTH_RATE.z) * dq;
        ((qdw + dqw - eq) * 0.5).into_coefficients()
    }
}

struct Mechanized {
    derivative_start: DynamicsDerivative,
    derivative_euler: DynamicsDerivative,
    k0: StoredDerivative,
    k1: StoredDerivative,
    euler: NominalState,
    raw_euler: Quaternion,
    end: NominalState,
    raw_end: Quaternion,
}

#[inline]
fn mechanize<const LINEARIZE: bool>(
    state: &NominalState,
    input: ImuInput,
    dt: f32,
) -> Result<Mechanized, ModelError> {
    state.validate()?;
    if !dt.is_finite() || dt <= 0. {
        return Err(ModelError::InvalidDuration);
    }
    if !input.is_finite() {
        return Err(ModelError::InvalidInput);
    }
    let (derivative_start, k0) = DynamicsDerivative::new::<LINEARIZE>(state, input);
    let (euler, raw_euler) = advance(state, k0.map(|x| dt * x))?;
    let (derivative_euler, k1) = DynamicsDerivative::new::<LINEARIZE>(&euler, input);
    let delta = Vector::from_fn(|i, _| 0.5 * dt * (k0[i] + k1[i]));
    let (end, raw_end) = advance(state, delta)?;
    Ok(Mechanized {
        derivative_start,
        derivative_euler,
        k0,
        k1,
        euler,
        raw_euler,
        end,
        raw_end,
    })
}

pub(crate) fn nominal_end(
    state: &NominalState,
    input: ImuInput,
    dt: f32,
) -> Result<NominalState, ModelError> {
    Ok(mechanize::<false>(state, input, dt)?.end)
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
    fn prediction_only_mechanization_matches_linearized_prediction() {
        let mut values = [0.; 23];
        values[..6].copy_from_slice(&[4_500_000., 1_000_000., 4_300_000., 10., 3., -1.]);
        values[6..10].copy_from_slice(&[0.8, 0.2, -0.3, 0.4]);
        values[16] = 1.;
        let mut state = NominalState::from_array(values).unwrap();
        for dt in [0.005, 0.01, 0.09] {
            let input = ImuInput {
                specific_force: Vector3::new(0.2, -0.7, -9.8),
                angular_rate: Vector3::new(0.01, -0.03, 0.2),
            };
            let prediction = Prediction::new(&state, input, dt).unwrap();
            let nominal = nominal_end(&state, input, dt).unwrap();
            assert_eq!(nominal, prediction.end);
            state = nominal;
        }
    }

    #[test]
    fn finite_extreme_gyro_does_not_collapse_equivariant_attitude_derivative() {
        let mut stored = [0.0; 23];
        stored[0] = 6_378_137.;
        stored[6] = 1.0;
        stored[16] = 1.0;
        let state = NominalState::from_array(stored).unwrap();
        for rate in [1.0, 1e22] {
            let input = ImuInput {
                specific_force: Vector3::new(0.0, 0.0, 0.0),
                angular_rate: Vector3::new(0.0, 0.0, rate),
            };
            let prediction = Prediction::new(&state, input, 0.01).unwrap();
            // Both angular rates are along ECEF Z, so left yaw commutes with
            // every integration stage. Its derivative is one, irrespective
            // of the input magnitude; floating overflow must not make it zero.
            assert!((*prediction.transition().at::<8, 8>() - 1.0).abs() < 1e-6);
        }
    }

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
    fn jacobian_stores_only_structurally_nonzero_blocks() {
        assert_eq!(core::mem::size_of::<DynamicJacobian>(), 99 * 4);
    }

    #[test]
    fn sparse_factor_propagation_matches_full_products() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[3..6].copy_from_slice(&[8., -2., 1.]);
        values[6..10].copy_from_slice(&[0.8, 0.2, -0.3, 0.4]);
        values[16] = 1.;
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
        let white = Matrix::<6, 6>::from_fn(|r, c| {
            if r <= c {
                0.02 * (1 + r + c) as f32
            } else {
                0.
            }
        });
        let mut factor = Factor::<21, 27>::zero();
        prediction.forecast_factors(&white, &mut factor);
        let expected_prior = prediction.transition();
        let expected_input = prediction.input_jacobian() * white;
        for row in 0..21 {
            for col in 0..21 {
                let want = expected_prior[(row, col)];
                assert!((factor[row][col] - want).abs() <= 2e-6 + 4e-6 * want.abs());
            }
            for col in 0..6 {
                let want = expected_input[(row, col)];
                assert!((factor[row][21 + col] - want).abs() <= 2e-8 + 4e-6 * want.abs());
            }
        }
    }

    #[test]
    fn compact_gnss_transport_matches_full_matrix_products() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[3..6].copy_from_slice(&[8., -2., 1.]);
        values[6..10].copy_from_slice(&[0.8, 0.2, -0.3, 0.4]);
        values[16..20].copy_from_slice(&[0.1, 0.3, 0.7, -0.4]);
        values[20] = 0.06;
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
            let instantaneous = measurement::gnss_at_timestamp(
                &dense.state,
                prediction.input,
                &Geometry::default(),
            );
            let actual = Prediction::transport_gnss(&dense, &instantaneous);
            let expected_h = instantaneous.h * dense.transition();
            let expected_d = instantaneous.h * dense.input_jacobian() + instantaneous.d;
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
                specific_force: Vector3::new(0.4, -1.2, -9.2),
                angular_rate: Vector3::new(0.2, -0.1, 0.3),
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
