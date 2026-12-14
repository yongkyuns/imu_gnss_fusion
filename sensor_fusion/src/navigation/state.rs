//! The nominal state and its OAN left-error coordinates.

use super::math::{
    Car, Ecef, Matrix, Position, Quaternion, Rotation, Sensor, Vector, Vector3, left_jacobian,
    left_lift, left_project,
};

pub const ERROR_DIM: usize = 21;
pub const NOMINAL_DIM: usize = 23;
pub type ErrorState = Vector<ERROR_DIM>;
pub type ErrorMatrix = Matrix<ERROR_DIM, ERROR_DIM>;
pub type InputJacobian = Matrix<ERROR_DIM, 6>;
pub(crate) type StoredDirection = Vector<NOMINAL_DIM>;

/// Block starts in the local error vector, never quaternion component indices.
pub struct ErrorIndex;
impl ErrorIndex {
    pub const POSITION: usize = 0;
    pub const VELOCITY: usize = 3;
    pub const ATTITUDE: usize = 6;
    pub const ACCEL_CORRECTION: usize = 9;
    pub const GYRO_CORRECTION: usize = 12;
    pub const MOUNT: usize = 15;
    pub const DELAY: usize = 18;
    pub const HEIGHT: usize = 19;
    pub const REAR_DISTANCE: usize = 20;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelError {
    InvalidState,
    InvalidDuration,
    InvalidEpoch,
    InvalidInput,
}

/// State at the IMU origin. Bias states are corrections ADDED to raw SI inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NominalState {
    pub x_e: Position<Ecef>,
    pub v_e: Vector3<Ecef>,
    pub q_es: Rotation<Ecef, Sensor>,
    pub b_f: Vector3<Sensor>,
    pub b_omega: Vector3<Sensor>,
    pub q_cs: Rotation<Car, Sensor>,
    /// Physical GNSS epoch = GNSS timestamp minus this offset.
    pub delay_s: f32,
    /// Positive upward from the IMU to the antenna in car coordinates.
    pub height_m: f32,
    /// Positive rearward from the IMU to the rear axle.
    pub rear_distance_m: f32,
}

impl NominalState {
    /// Stored order x(3),v(3),q_es(4),b_f(3),b_omega(3),q_cs(4),delay,height,rear.
    pub fn from_array(a: [f64; NOMINAL_DIM]) -> Result<Self, ModelError> {
        if !a.iter().all(|v| v.is_finite()) {
            return Err(ModelError::InvalidState);
        }
        let state = Self {
            x_e: Position::from_array([a[0], a[1], a[2]]),
            v_e: Vector3::from_array([a[3] as f32, a[4] as f32, a[5] as f32]),
            q_es: Rotation::new([a[6] as f32, a[7] as f32, a[8] as f32, a[9] as f32])
                .ok_or(ModelError::InvalidState)?,
            b_f: Vector3::from_array([a[10] as f32, a[11] as f32, a[12] as f32]),
            b_omega: Vector3::from_array([a[13] as f32, a[14] as f32, a[15] as f32]),
            q_cs: Rotation::new([a[16] as f32, a[17] as f32, a[18] as f32, a[19] as f32])
                .ok_or(ModelError::InvalidState)?,
            delay_s: a[20] as f32,
            height_m: a[21] as f32,
            rear_distance_m: a[22] as f32,
        };
        state.validate()?;
        Ok(state)
    }
    pub fn to_array(&self) -> [f64; NOMINAL_DIM] {
        let p = *self.x_e.as_vector();
        let v = *self.v_e.as_vector();
        let q = self.q_es.quaternion();
        let f = *self.b_f.as_vector();
        let w = *self.b_omega.as_vector();
        let m = self.q_cs.quaternion();
        [
            p[0],
            p[1],
            p[2],
            v[0] as f64,
            v[1] as f64,
            v[2] as f64,
            q[0] as f64,
            q[1] as f64,
            q[2] as f64,
            q[3] as f64,
            f[0] as f64,
            f[1] as f64,
            f[2] as f64,
            w[0] as f64,
            w[1] as f64,
            w[2] as f64,
            m[0] as f64,
            m[1] as f64,
            m[2] as f64,
            m[3] as f64,
            self.delay_s as f64,
            self.height_m as f64,
            self.rear_distance_m as f64,
        ]
    }
    pub fn validate(&self) -> Result<(), ModelError> {
        if !self.x_e.is_finite()
            || !self.v_e.is_finite()
            || !self.b_f.is_finite()
            || !self.b_omega.is_finite()
            || ![self.delay_s, self.height_m, self.rear_distance_m]
                .iter()
                .all(|x| x.is_finite())
        {
            return Err(ModelError::InvalidState);
        }
        // Gravity is singular at the centre. No artificial physical lower bound.
        if self.x_e.as_vector().iter().all(|x| *x == 0.) {
            return Err(ModelError::InvalidState);
        }
        Ok(())
    }
    pub fn car_attitude(&self) -> Rotation<Ecef, Car> {
        self.q_es * self.q_cs.inverse()
    }
    /// Inject one true-minus-nominal correction, with exact left rotations.
    pub fn inject(&self, dx: &ErrorState) -> Result<Self, ModelError> {
        if !dx.iter().all(|x| x.is_finite()) {
            return Err(ModelError::InvalidState);
        }
        let mut s = *self;
        s.x_e += Vector3::from_vector(dx.segment_at::<3, { ErrorIndex::POSITION }>().cast());
        s.v_e += Vector3::from_vector(*dx.segment_at::<3, { ErrorIndex::VELOCITY }>());
        s.b_f += Vector3::from_vector(*dx.segment_at::<3, { ErrorIndex::ACCEL_CORRECTION }>());
        s.b_omega += Vector3::from_vector(*dx.segment_at::<3, { ErrorIndex::GYRO_CORRECTION }>());
        s.q_es = self
            .q_es
            .corrected(Vector3::from_vector(
                *dx.segment_at::<3, { ErrorIndex::ATTITUDE }>(),
            ))
            .ok_or(ModelError::InvalidState)?;
        s.q_cs = self
            .q_cs
            .corrected(Vector3::from_vector(
                *dx.segment_at::<3, { ErrorIndex::MOUNT }>(),
            ))
            .ok_or(ModelError::InvalidState)?;
        s.delay_s += *dx.at::<{ ErrorIndex::DELAY }, 0>();
        s.height_m += *dx.at::<{ ErrorIndex::HEIGHT }, 0>();
        s.rear_distance_m += *dx.at::<{ ErrorIndex::REAR_DISTANCE }, 0>();
        s.validate()?;
        Ok(s)
    }
    pub(crate) fn lift(&self, e: &ErrorState) -> StoredDirection {
        let q = left_lift(self.q_es.quaternion(), e.segment_at::<3, 6>());
        let m = left_lift(self.q_cs.quaternion(), e.segment_at::<3, 15>());
        Vector::from_array([
            e[0], e[1], e[2], e[3], e[4], e[5], q[0], q[1], q[2], q[3], e[9], e[10], e[11], e[12],
            e[13], e[14], m[0], m[1], m[2], m[3], e[18], e[19], e[20],
        ])
    }
    pub(crate) fn project(&self, d: &StoredDirection) -> ErrorState {
        let q = left_project(
            self.q_es.quaternion(),
            Quaternion::from_coefficients(*d.segment_at::<4, 6>()),
        );
        let m = left_project(
            self.q_cs.quaternion(),
            Quaternion::from_coefficients(*d.segment_at::<4, 16>()),
        );
        Vector::from_array([
            d[0], d[1], d[2], d[3], d[4], d[5], q[0], q[1], q[2], d[10], d[11], d[12], d[13],
            d[14], d[15], m[0], m[1], m[2], d[20], d[21], d[22],
        ])
    }
}

/// Full rotation-chart reset for both attitude and mounting corrections.
pub fn reset_jacobian(correction: &ErrorState) -> ErrorMatrix {
    let mut reset = Matrix::eye();
    reset
        .block_mut_at::<3, 3, { ErrorIndex::ATTITUDE }, { ErrorIndex::ATTITUDE }>()
        .copy_from(&left_jacobian(
            correction.segment_at::<3, { ErrorIndex::ATTITUDE }>(),
        ));
    reset
        .block_mut_at::<3, 3, { ErrorIndex::MOUNT }, { ErrorIndex::MOUNT }>()
        .copy_from(&left_jacobian(
            correction.segment_at::<3, { ErrorIndex::MOUNT }>(),
        ));
    reset
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn state_coordinates_lift_and_project_are_inverse() {
        let mut a = [0.; 23];
        a[0] = 6_378_137.;
        a[6] = 1.;
        a[16] = 1.;
        let s = NominalState::from_array(a).unwrap();
        let e = Vector::from_fn(|i, _| 0.01 * (i as f32 - 10.));
        assert_eq!(s.project(&s.lift(&e)), e);
        assert_eq!(s.inject(&Vector::zeros()).unwrap(), s);
        let mut dx = Vector::zeros();
        dx[15] = 0.2;
        assert!(reset_jacobian(&dx)[(16, 17)].abs() > 0.09);
    }
}
