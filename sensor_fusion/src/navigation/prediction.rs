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
use stack_algebra::Quaternion;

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
    k0: StoredDirection,
    k1: StoredDirection,
    raw_euler: [Quaternion; 2],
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
        let (end, _) = advance(state, delta)?;
        let mut p = Self {
            start: *state,
            euler,
            end,
            derivative_start,
            derivative_euler,
            transition: Matrix::zeros(),
            input_jacobian: Matrix::zeros(),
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
            .chain(p.input_jacobian.iter())
            .all(|x| x.is_finite())
        {
            return Err(ModelError::InvalidState);
        }
        Ok(p)
    }

    pub fn dense(&self, offset: f32) -> Result<DensePrediction, ModelError> {
        let (state, raw) = self.state_and_normalization_at(offset)?;
        let beta = offset * offset / (2. * self.dt);
        let mut transition = Matrix::zeros();
        let mut input_jacobian = Matrix::zeros();
        for col in 0..27 {
            let (d0, dk0, _de, dk1) = self.direction(col);
            let dr = Vector::from_fn(|i, _| d0[i] + (offset - beta) * dk0[i] + beta * dk1[i]);
            let tangent = state.project(&normalize_direction(raw, dr));
            for r in 0..21 {
                if col < 21 {
                    transition[(r, col)] = tangent[r];
                } else {
                    input_jacobian[(r, col - 21)] = tangent[r];
                }
            }
        }
        let fraction = offset / self.dt;
        let derivative =
            Vector::from_fn(|i, _| (1. - fraction) * self.k0[i] + fraction * self.k1[i]);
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
    ) -> Result<(NominalState, [Quaternion; 2]), ModelError> {
        if !offset.is_finite() || offset < 0. || offset > self.dt {
            return Err(ModelError::InvalidEpoch);
        }
        let beta = offset * offset / (2. * self.dt);
        let delta = Vector::from_fn(|i, _| (offset - beta) * self.k0[i] + beta * self.k1[i]);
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
            let h1 = m1.h.matvec(&stage_error);
            for r in 0..4 {
                if col < 21 {
                    result.h[(r, col)] = 0.5 * self.dt * (m0.h[(r, col)] + h1[r]);
                } else {
                    let u = col - 21;
                    result.d[(r, u)] = 0.5 * self.dt * (m0.d[(r, u)] + h1[r] + m1.d[(r, u)]);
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
        instantaneous.h.mul_into(&dense.transition, &mut result.h);
        instantaneous
            .h
            .mul_into(&dense.input_jacobian, &mut result.d);
        result.d += instantaneous.d;
        let delay_derivative = instantaneous.h.matvec(&dense.time_derivative);
        for r in 0..6 {
            result.h[(r, 18)] -= delay_derivative[r];
        }
        result
    }

    fn direction(
        &self,
        column: usize,
    ) -> (
        StoredDirection,
        StoredDirection,
        StoredDirection,
        StoredDirection,
    ) {
        let mut e = Vector::zeros();
        let mut noise = Vector::zeros();
        if column < 21 {
            e[column] = 1.;
        } else {
            noise[column - 21] = 1.;
        }
        let d0 = self.start.lift(&e);
        let dk0 = self.derivative_start.apply(&d0, noise);
        let dr = Vector::from_fn(|i, _| d0[i] + self.dt * dk0[i]);
        let de = normalize_direction(self.raw_euler, dr);
        let dk1 = self.derivative_euler.apply(&de, noise);
        (d0, dk0, de, dk1)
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
    let inverse_radius = 1. / libm::sqrtf(x.dot(&x));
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
    let c = state.q_es.matrix();
    let (_, gamma) = gravity(state.x_e);
    let force_e = c * (input.specific_force + state.b_f).into_vector();
    let omega = skew(EARTH_RATE.as_vector());
    a.block_mut_at::<3, 3, 0, 3>()
        .copy_from(&Matrix::<3, 3>::eye());
    a.block_mut_at::<3, 3, 3, 0>().copy_from(&gamma);
    a.block_mut_at::<3, 3, 3, 3>().copy_from(&(omega * -2.));
    a.block_mut_at::<3, 3, 3, 6>().copy_from(&(-skew(&force_e)));
    a.block_mut_at::<3, 3, 3, 9>().copy_from(&c);
    a.block_mut_at::<3, 3, 6, 6>().copy_from(&(-omega));
    a.block_mut_at::<3, 3, 6, 12>().copy_from(&c);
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
    fn new(state: &NominalState, input: ImuInput) -> (Self, StoredDirection) {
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
        let mut dynamics = StoredDirection::zeros();
        let force = Vector3::<Ecef>::from_vector(c * f.into_vector());
        let acceleration = g + force - EARTH_RATE.cross(&state.v_e) * 2.;
        dynamics
            .block_mut_at::<3, 1, 0, 0>()
            .copy_from(state.v_e.as_vector());
        dynamics
            .block_mut_at::<3, 1, 3, 0>()
            .copy_from(acceleration.as_vector());
        let qw = q * Quaternion::new(0., w.x, w.y, w.z);
        let eq = Quaternion::new(0., EARTH_RATE.x, EARTH_RATE.y, EARTH_RATE.z) * q;
        dynamics
            .block_mut_at::<4, 1, 6, 0>()
            .copy_from(&((qw - eq) * 0.5).into_coefficients());
        (derivative, dynamics)
    }
    fn apply(&self, d: &StoredDirection, noise: Vector<6>) -> StoredDirection {
        let mut out = StoredDirection::zeros();
        let position = d.block_at::<3, 1, 0, 0>().to_matrix();
        let velocity = d.block_at::<3, 1, 3, 0>().to_matrix();
        let attitude = d.block_at::<4, 1, 6, 0>().to_matrix();
        let force =
            d.block_at::<3, 1, 10, 0>().to_matrix() + noise.block_at::<3, 1, 0, 0>().to_matrix();
        let acceleration = self.gamma * position - EARTH_RATE.as_vector().cross(&velocity) * 2.
            + self.c * force
            + self.jc * attitude;
        out.block_mut_at::<3, 1, 0, 0>().copy_from(&velocity);
        out.block_mut_at::<3, 1, 3, 0>().copy_from(&acceleration);
        let dq = Quaternion::from_coefficients(attitude);
        let dw = Quaternion::new(0., d[13] + noise[3], d[14] + noise[4], d[15] + noise[5]);
        let qdw = self.q * dw;
        let dqw = dq * Quaternion::new(0., self.w.x, self.w.y, self.w.z);
        let eq = Quaternion::new(0., EARTH_RATE.x, EARTH_RATE.y, EARTH_RATE.z) * dq;
        out.block_mut_at::<4, 1, 6, 0>()
            .copy_from(&((qdw + dqw - eq) * 0.5).into_coefficients());
        out
    }
}

fn advance(
    state: &NominalState,
    delta: StoredDirection,
) -> Result<(NominalState, [Quaternion; 2]), ModelError> {
    let mut next = *state;
    next.x_e = next.x_e + Vector3::from_vector(delta.block_at::<3, 1, 0, 0>().to_matrix().cast());
    next.v_e = next.v_e + Vector3::from_vector(delta.block_at::<3, 1, 3, 0>().to_matrix());
    next.b_f = next.b_f + Vector3::from_vector(delta.block_at::<3, 1, 10, 0>().to_matrix());
    next.b_omega = next.b_omega + Vector3::from_vector(delta.block_at::<3, 1, 13, 0>().to_matrix());
    let qr = state.q_es.quaternion()
        + Quaternion::from_coefficients(delta.block_at::<4, 1, 6, 0>().to_matrix());
    let mr = state.q_cs.quaternion()
        + Quaternion::from_coefficients(delta.block_at::<4, 1, 16, 0>().to_matrix());
    next.q_es = Rotation::from_quaternion(qr).ok_or(ModelError::InvalidState)?;
    next.q_cs = Rotation::from_quaternion(mr).ok_or(ModelError::InvalidState)?;
    next.delay_s += *delta.at::<20, 0>();
    next.height_m += *delta.at::<21, 0>();
    next.rear_distance_m += *delta.at::<22, 0>();
    next.validate()?;
    Ok((next, [qr, mr]))
}
fn normalize_direction(raw: [Quaternion; 2], mut d: StoredDirection) -> StoredDirection {
    let attitude = normalization_derivative(
        raw[0],
        Quaternion::from_coefficients(d.block_at::<4, 1, 6, 0>().to_matrix()),
    );
    let mounting = normalization_derivative(
        raw[1],
        Quaternion::from_coefficients(d.block_at::<4, 1, 16, 0>().to_matrix()),
    );
    d.block_mut_at::<4, 1, 6, 0>()
        .copy_from(&attitude.into_coefficients());
    d.block_mut_at::<4, 1, 16, 0>()
        .copy_from(&mounting.into_coefficients());
    d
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
}
