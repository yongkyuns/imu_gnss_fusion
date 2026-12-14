//! Earth frames, geodesy and gravity-based navigation initialization.
//!
//! Reusable vectors, rotations and rotation calculus come from stack-algebra.

pub use stack_algebra::robotics::{
    QuaternionNormalization, Rotation, RotationMatrix, Vector3, left_jacobian, left_lift,
    left_project, quaternion_product, rotation_derivative, rotation_matrix,
    rotation_vector_quaternion, skew,
};
pub use stack_algebra::{Matrix, Quaternion, Vector};

/// Global positions retain double precision to resolve local distances in ECEF.
pub type Position<F> = stack_algebra::robotics::Point3<F, f64>;
pub type Mat3 = Matrix<3, 3>;
pub const IDENTITY3: Mat3 = Matrix::from_columns([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
pub const EARTH_RATE: Vector3<Ecef> = Vector3::from_array([0., 0., 7.292_115e-5]);

/// Earth-centred, Earth-fixed axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ecef {}
/// Fixed-calibrated IMU sensor axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sensor {}
/// Car axes: forward, right, down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Car {}
/// Local north, east, down axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ned {}

const WGS84_A: f64 = 6_378_137.;
const WGS84_F: f64 = 1. / 298.257_223_563;
const WGS84_E2: f64 = WGS84_F * (2. - WGS84_F);

/// WGS84 latitude/longitude in radians and ellipsoidal height in metres.
pub fn geodetic_to_ecef(
    latitude_rad: f64,
    longitude_rad: f64,
    height_m: f64,
) -> Option<Position<Ecef>> {
    if !latitude_rad.is_finite()
        || latitude_rad.abs() > core::f64::consts::FRAC_PI_2
        || !longitude_rad.is_finite()
        || !height_m.is_finite()
    {
        return None;
    }
    let (slat, clat) = (
        crate::float::sin(latitude_rad),
        crate::float::cos(latitude_rad),
    );
    let (slon, clon) = (
        crate::float::sin(longitude_rad),
        crate::float::cos(longitude_rad),
    );
    let n = WGS84_A / crate::float::sqrt(1. - WGS84_E2 * slat * slat);
    let p = Position::from_array([
        (n + height_m) * clat * clon,
        (n + height_m) * clat * slon,
        (n * (1. - WGS84_E2) + height_m) * slat,
    ]);
    p.is_finite().then_some(p)
}

/// Inverse WGS84 conversion. At a pole longitude is defined as zero.
/// Returns latitude and longitude in radians, then ellipsoidal height in metres.
pub fn ecef_to_geodetic(position: Position<Ecef>) -> Option<[f64; 3]> {
    if !position.is_finite() {
        return None;
    }
    let [x, y, z] = position.into_array();
    let p = crate::float::hypot(x, y);
    if p == 0. {
        if z == 0. {
            return None;
        }
        return Some([
            core::f64::consts::FRAC_PI_2.copysign(z),
            0.,
            z.abs() - WGS84_A * (1. - WGS84_F),
        ]);
    }
    let mut latitude = crate::float::atan2(z, p * (1. - WGS84_E2));
    // Fixed work and a bounded error for the terrestrial navigation domain.
    // Latitude iteration has contraction approximately e^2 near the surface.
    for _ in 0..8 {
        let sin_latitude = crate::float::sin(latitude);
        let n = WGS84_A / crate::float::sqrt(1. - WGS84_E2 * sin_latitude * sin_latitude);
        latitude = crate::float::atan2(z + WGS84_E2 * n * sin_latitude, p);
    }
    let (s, c) = (crate::float::sin(latitude), crate::float::cos(latitude));
    let n = WGS84_A / crate::float::sqrt(1. - WGS84_E2 * s * s);
    // Projection along the ellipsoid normal remains well behaved at the poles.
    let height = p * c + z * s - n * (1. - WGS84_E2 * s * s);
    let result = [latitude, crate::float::atan2(y, x), height];
    result.iter().all(|x| x.is_finite()).then_some(result)
}

/// Local north/east/down axes expressed in ECEF, at the given radians.
pub fn ned_to_ecef(latitude_rad: f64, longitude_rad: f64) -> Option<Rotation<Ecef, Ned>> {
    if !latitude_rad.is_finite()
        || latitude_rad.abs() > core::f64::consts::FRAC_PI_2
        || !longitude_rad.is_finite()
    {
        return None;
    }
    let (slat, clat) = (
        crate::float::sin(latitude_rad) as f32,
        crate::float::cos(latitude_rad) as f32,
    );
    let (slon, clon) = (
        crate::float::sin(longitude_rad) as f32,
        crate::float::cos(longitude_rad) as f32,
    );
    Rotation::from_matrix(Matrix::from_rows([
        [-slat * clon, -slon, -clat * clon],
        [-slat * slon, clon, -clat * slon],
        [clat, 0., -slat],
    ]))
}

/// One stationary gravity initialization with an externally chosen sensor yaw.
/// Specific force points upward at rest. This seed cannot identify vehicle bank
/// separately from mounting tilt; its uncertainty belongs in the supplied prior.
pub fn gravity_alignment(
    specific_force: Vector3<Sensor>,
    sensor_yaw_rad: f32,
) -> Option<Rotation<Ned, Sensor>> {
    if !specific_force.is_finite() || !sensor_yaw_rad.is_finite() {
        return None;
    }
    let down = -specific_force.normalized()?;
    let roll = crate::float::atan2f(down.y, down.z);
    let pitch = crate::float::atan2f(-down.x, crate::float::hypotf(down.y, down.z));
    let qz = rotation_vector_quaternion(&Vector::from_array([0., 0., sensor_yaw_rad]));
    let qy = rotation_vector_quaternion(&Vector::from_array([0., pitch, 0.]));
    let qx = rotation_vector_quaternion(&Vector::from_array([roll, 0., 0.]));
    Rotation::from_quaternion(qz * qy * qx)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_extreme_gyro_does_not_collapse_equivariant_attitude_derivative() {
        use super::super::prediction::{ImuInput, Prediction};
        use super::super::state::NominalState;
        let mut stored = [0.0; 23];
        stored[0] = WGS84_A;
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
    fn geodetic_conversion_roundtrips_near_and_at_poles() {
        for [latitude, longitude, height] in [
            [0., 0., 0.],
            [0.77, -1.3, 152.],
            [-1.2, 3., -50.],
            [core::f64::consts::FRAC_PI_2 - 1e-10, 1., 10_000.],
        ] {
            let point = geodetic_to_ecef(latitude, longitude, height).unwrap();
            let recovered = ecef_to_geodetic(point).unwrap();
            assert!((recovered[0] - latitude).abs() < 1e-12);
            assert!((recovered[1] - longitude).abs() < 1e-12);
            assert!((recovered[2] - height).abs() < 1e-7);
        }
        let pole =
            ecef_to_geodetic(Position::from_array([0., 0., WGS84_A * (1. - WGS84_F)])).unwrap();
        assert_eq!(pole, [core::f64::consts::FRAC_PI_2, 0., 0.]);
        let north = ned_to_ecef(0., 0.)
            .unwrap()
            .rotate(Vector3::from_array([1., 0., 0.]));
        for (actual, expected) in north.into_array().into_iter().zip([0., 0., 1.]) {
            assert!((actual - expected).abs() < 2e-7);
        }
    }
    #[test]
    fn gravity_seed_uses_upward_specific_force_and_external_yaw() {
        let qz = rotation_vector_quaternion(&Vector::from_array([0., 0., 0.7]));
        let qy = rotation_vector_quaternion(&Vector::from_array([0., -0.2, 0.]));
        let qx = rotation_vector_quaternion(&Vector::from_array([0.4, 0., 0.]));
        let truth = Rotation::<Ned, Sensor>::from_quaternion(qz * qy * qx).unwrap();
        let force = truth.inverse().rotate(Vector3::from_array([0., 0., -9.8]));
        let seeded = gravity_alignment(force, 0.7).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((truth.matrix()[(i, j)] - seeded.matrix()[(i, j)]).abs() < 3e-7);
            }
        }
    }
}
