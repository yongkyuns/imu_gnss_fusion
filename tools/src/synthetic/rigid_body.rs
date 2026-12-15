//! Independent double-precision kinematics for synthetic sensor geometry.
//!
//! A trajectory describes one rigid-body reference point. IMU, antenna and
//! rear-point positions must all be derived from that same motion. These
//! helpers do not call the navigation predictor or its measurement models.

use stack_algebra::robotics::UnitQuaternion;
use stack_algebra::{Matrix, Vector};

const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const EARTH_RATE_RADPS: f64 = 7.292_115e-5;

/// Position and its first two derivatives in Earth-fixed axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointKinematics {
    pub position_ecef_m: [f64; 3],
    pub velocity_ecef_mps: [f64; 3],
    pub acceleration_ecef_mps2: [f64; 3],
}

/// Rigid-body motion at one physical instant, before mounting or sensor noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodySample {
    pub reference: PointKinematics,
    /// Car forward/right/down coordinates mapped to ECEF.
    pub car_to_ecef: [[f64; 3]; 3],
    /// Car angular motion relative to ECEF, expressed in car axes.
    pub angular_rate_car_radps: [f64; 3],
    pub angular_accel_car_radps2: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IdealImu {
    pub gyro_sensor_radps: [f64; 3],
    pub accel_sensor_mps2: [f64; 3],
}

impl RigidBodySample {
    /// Construct a trajectory in a **fixed** NED frame at the supplied anchor.
    ///
    /// `anchor_lla` is latitude/longitude in radians and height in metres.
    /// `q_nc` maps car to that fixed NED frame. Its angular-rate inputs are
    /// relative to the same fixed frame; no moving-NED transport rate is added.
    #[allow(clippy::too_many_arguments)]
    pub fn from_local_ned(
        anchor_lla: [f64; 3],
        position_ned_m: [f64; 3],
        velocity_ned_mps: [f64; 3],
        acceleration_ned_mps2: [f64; 3],
        q_nc: [f64; 4],
        angular_rate_car_radps: [f64; 3],
        angular_accel_car_radps2: [f64; 3],
    ) -> Option<Self> {
        let c_en = Matrix::from_rows(ned_to_ecef(anchor_lla[0], anchor_lla[1])?);
        let c_nc = Matrix::from_rows(quaternion_matrix(q_nc)?);
        let origin = Vector::from_array(geodetic_to_ecef(anchor_lla)?);
        let result = Self {
            reference: PointKinematics {
                position_ecef_m: (origin + c_en * Vector::from_array(position_ned_m)).into_array(),
                velocity_ecef_mps: (c_en * Vector::from_array(velocity_ned_mps)).into_array(),
                acceleration_ecef_mps2: (c_en * Vector::from_array(acceleration_ned_mps2))
                    .into_array(),
            },
            car_to_ecef: (c_en * c_nc).to_rows(),
            angular_rate_car_radps,
            angular_accel_car_radps2,
        };
        [
            result.reference.position_ecef_m,
            result.reference.velocity_ecef_mps,
            result.reference.acceleration_ecef_mps2,
            angular_rate_car_radps,
            angular_accel_car_radps2,
        ]
        .iter()
        .flatten()
        .all(|x| x.is_finite())
        .then_some(result)
    }

    /// Motion of any fixed point on the body. The offset is reference-to-point.
    pub fn point(&self, offset_car_m: [f64; 3]) -> PointKinematics {
        let rotation = Matrix::from_rows(self.car_to_ecef);
        let offset = Vector::from_array(offset_car_m);
        let omega = Vector::from_array(self.angular_rate_car_radps);
        let alpha = Vector::from_array(self.angular_accel_car_radps2);
        let lever_velocity = omega.cross(&offset);
        let lever_acceleration = alpha.cross(&offset) + omega.cross(&lever_velocity);
        PointKinematics {
            position_ecef_m: (Vector::from_array(self.reference.position_ecef_m)
                + rotation * offset)
                .into_array(),
            velocity_ecef_mps: (Vector::from_array(self.reference.velocity_ecef_mps)
                + rotation * lever_velocity)
                .into_array(),
            acceleration_ecef_mps2: (Vector::from_array(self.reference.acceleration_ecef_mps2)
                + rotation * lever_acceleration)
                .into_array(),
        }
    }

    /// Ideal sensor reading at an offset IMU, including Earth rotation and
    /// Coriolis acceleration. `q_cs` maps sensor axes to car axes.
    pub fn imu(&self, imu_offset_car_m: [f64; 3], q_cs: [f64; 4]) -> Option<IdealImu> {
        let point = self.point(imu_offset_car_m);
        let car_to_sensor = Matrix::from_rows(quaternion_matrix(q_cs)?).T();
        let earth_to_car = Matrix::from_rows(self.car_to_ecef).T();
        let earth_rate = Vector::from_array([0.0, 0.0, EARTH_RATE_RADPS]);
        let specific_force_e = Vector::from_array(point.acceleration_ecef_mps2)
            - Vector::from_array(effective_gravity_ecef(point.position_ecef_m)?)
            + earth_rate.cross(&Vector::from_array(point.velocity_ecef_mps)) * 2.0;
        let angular_rate_c =
            Vector::from_array(self.angular_rate_car_radps) + earth_to_car * earth_rate;
        Some(IdealImu {
            gyro_sensor_radps: (car_to_sensor * angular_rate_c).into_array(),
            accel_sensor_mps2: (car_to_sensor * earth_to_car * specific_force_e).into_array(),
        })
    }
}

/// WGS84 latitude/longitude in radians and ellipsoidal height in metres.
pub fn geodetic_to_ecef(lla: [f64; 3]) -> Option<[f64; 3]> {
    let [latitude, longitude, height] = lla;
    if !lla.iter().all(|x| x.is_finite()) || latitude.abs() > std::f64::consts::FRAC_PI_2 {
        return None;
    }
    let e2 = WGS84_F * (2.0 - WGS84_F);
    let (sin_lat, cos_lat) = latitude.sin_cos();
    let (sin_lon, cos_lon) = longitude.sin_cos();
    let radius = WGS84_A / (1.0 - e2 * sin_lat * sin_lat).sqrt();
    Some([
        (radius + height) * cos_lat * cos_lon,
        (radius + height) * cos_lat * sin_lon,
        (radius * (1.0 - e2) + height) * sin_lat,
    ])
}

/// Fixed local north/east/down basis vectors expressed in ECEF.
pub fn ned_to_ecef(latitude: f64, longitude: f64) -> Option<[[f64; 3]; 3]> {
    if !latitude.is_finite()
        || !longitude.is_finite()
        || latitude.abs() > std::f64::consts::FRAC_PI_2
    {
        return None;
    }
    let (slat, clat) = latitude.sin_cos();
    let (slon, clon) = longitude.sin_cos();
    Some([
        [-slat * clon, -slon, -clat * clon],
        [-slat * slon, clon, -clat * slon],
        [clat, 0.0, -slat],
    ])
}

/// Quaternion coefficients are scalar-first: `[w, x, y, z]`.
pub fn quaternion_matrix(q: [f64; 4]) -> Option<[[f64; 3]; 3]> {
    UnitQuaternion::<f64>::new(q).map(|q| q.matrix().to_rows())
}

/// Effective J2 gravity in the rotating Earth frame. Centrifugal acceleration
/// is included once here; `imu()` supplies Coriolis acceleration separately.
/// This independent f64 expression uses the same physical field as the filter.
pub fn effective_gravity_ecef(position: [f64; 3]) -> Option<[f64; 3]> {
    const MU: f64 = 3.986_004_4e14;
    const J2: f64 = 1.082_629_8e-3;
    if !position.iter().all(|x| x.is_finite()) {
        return None;
    }
    let [x, y, z] = position;
    let radius_squared = x * x + y * y + z * z;
    if radius_squared == 0.0 || !radius_squared.is_finite() {
        return None;
    }
    let radius = radius_squared.sqrt();
    let radial_scale = -MU / (radius_squared * radius);
    let flattening_term = 1.5 * J2 * WGS84_A * WGS84_A / radius_squared;
    let z_term = 5.0 * z * z / radius_squared;
    let equatorial_scale = radial_scale * (1.0 + flattening_term * (1.0 - z_term));
    let polar_scale = radial_scale * (1.0 + flattening_term * (3.0 - z_term));
    let centrifugal_scale = EARTH_RATE_RADPS * EARTH_RATE_RADPS;
    Some([
        (equatorial_scale + centrifugal_scale) * x,
        (equatorial_scale + centrifugal_scale) * y,
        polar_scale * z,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(actual: [f64; 3], expected: [f64; 3], tolerance: f64) {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!(
                (a - e).abs() <= tolerance,
                "actual {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn offset_points_have_tangential_velocity_and_centripetal_acceleration() {
        let body = RigidBodySample {
            reference: PointKinematics {
                position_ecef_m: [WGS84_A, 0.0, 0.0],
                velocity_ecef_mps: [1.0, 2.0, 3.0],
                acceleration_ecef_mps2: [0.0; 3],
            },
            car_to_ecef: Matrix::<3, 3, f64>::eye().to_rows(),
            angular_rate_car_radps: [0.0, 0.0, 2.0],
            angular_accel_car_radps2: [0.0, 0.0, 3.0],
        };
        let point = body.point([4.0, 0.0, 0.0]);
        near(point.position_ecef_m, [WGS84_A + 4.0, 0.0, 0.0], 0.0);
        near(point.velocity_ecef_mps, [1.0, 10.0, 3.0], 0.0);
        near(point.acceleration_ecef_mps2, [-16.0, 12.0, 0.0], 0.0);
    }

    #[test]
    fn stationary_imu_sees_earth_rotation_and_supporting_force() {
        let body = RigidBodySample::from_local_ned(
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            [0.0; 3],
        )
        .unwrap();
        let sample = body.imu([0.0; 3], [1.0, 0.0, 0.0, 0.0]).unwrap();
        near(
            sample.gyro_sensor_radps,
            [EARTH_RATE_RADPS, 0.0, 0.0],
            1e-15,
        );
        near(
            [
                sample.accel_sensor_mps2[0],
                sample.accel_sensor_mps2[1],
                0.0,
            ],
            [0.0; 3],
            1e-15,
        );
        assert!((-9.81..-9.77).contains(&sample.accel_sensor_mps2[2]));
    }

    #[test]
    fn moving_body_coriolis_and_sensor_mount_are_applied_once() {
        let stationary = RigidBodySample::from_local_ned(
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            [0.0; 3],
        )
        .unwrap();
        let mut moving = stationary;
        moving.reference.velocity_ecef_mps = [0.0, 10.0, 0.0];
        let q_cs = UnitQuaternion::<f64>::from_euler_zyx(0.0, 0.0, std::f64::consts::FRAC_PI_2)
            .unwrap()
            .quaternion()
            .into_array();
        let unmounted = stationary.imu([0.0; 3], [1.0, 0.0, 0.0, 0.0]).unwrap();
        let mounted = moving.imu([0.0; 3], q_cs).unwrap();
        near(
            mounted.gyro_sensor_radps,
            [0.0, -EARTH_RATE_RADPS, 0.0],
            1e-15,
        );
        assert!(
            (mounted.accel_sensor_mps2[2]
                - unmounted.accel_sensor_mps2[2]
                - 20.0 * EARTH_RATE_RADPS)
                .abs()
                < 1e-12
        );
    }
}
