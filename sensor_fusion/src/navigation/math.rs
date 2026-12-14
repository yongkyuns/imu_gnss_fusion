//! Small fixed-size geometry primitives. `Rotation<A, B>` maps frame B into A.

use core::marker::PhantomData;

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

/// A vector whose expression frame is checked at rotation boundaries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vector3<F> {
    pub components: [f32; 3],
    frame: PhantomData<F>,
}

impl<F> Vector3<F> {
    pub const fn new(components: [f32; 3]) -> Self {
        Self {
            components,
            frame: PhantomData,
        }
    }
    pub fn is_finite(&self) -> bool {
        self.components.iter().all(|x| x.is_finite())
    }
}

/// Global position retains double precision to resolve local distances in ECEF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Position<F> {
    pub components: [f64; 3],
    frame: PhantomData<F>,
}
impl<F> Position<F> {
    pub const fn new(components: [f64; 3]) -> Self {
        Self {
            components,
            frame: PhantomData,
        }
    }
    pub fn is_finite(&self) -> bool {
        self.components.iter().all(|x| x.is_finite())
    }
}

/// Scalar-first Hamilton unit quaternion, mapping `From` coordinates to `To`.
/// Construction rejects non-finite and zero quaternions; its storage is private.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotation<To, From> {
    quaternion: [f32; 4],
    frames: PhantomData<(To, From)>,
}

impl<To, From> Rotation<To, From> {
    pub fn new(quaternion: [f32; 4]) -> Option<Self> {
        if !quaternion.iter().all(|x| x.is_finite()) {
            return None;
        }
        // Scale first: even a finite but very large quaternion is normalizable.
        let scale = quaternion.iter().fold(0.0_f32, |a, x| a.max(x.abs()));
        if scale == 0.0 {
            return None;
        }
        let mut q = quaternion.map(|x| x / scale);
        let norm = crate::float::sqrtf(q.iter().map(|x| x * x).sum());
        for x in &mut q {
            *x /= norm;
        }
        Some(Self {
            quaternion: q,
            frames: PhantomData,
        })
    }
    pub const fn identity() -> Self {
        Self {
            quaternion: [1.0, 0.0, 0.0, 0.0],
            frames: PhantomData,
        }
    }
    pub const fn quaternion(&self) -> [f32; 4] {
        self.quaternion
    }
    pub fn matrix(&self) -> Mat3 {
        rotation_matrix(self.quaternion)
    }
    /// Construct from a proper orthogonal matrix. Validation tolerates only
    /// accumulated single-precision roundoff, not a shear or reflection.
    pub fn from_matrix(c: Mat3) -> Option<Self> {
        if !c.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        let gram = mat_mul(c, transpose(c));
        let tolerance = 64. * f32::EPSILON;
        for i in 0..3 {
            for j in 0..3 {
                if (gram[i][j] - if i == j { 1. } else { 0. }).abs() > tolerance {
                    return None;
                }
            }
        }
        let determinant = dot(c[0], cross(c[1], c[2]));
        if (determinant - 1.).abs() > tolerance {
            return None;
        }
        let trace = c[0][0] + c[1][1] + c[2][2];
        let mut q = [0.; 4];
        if trace > 0. {
            let s = 2. * crate::float::sqrtf(1. + trace);
            q = [
                0.25 * s,
                (c[2][1] - c[1][2]) / s,
                (c[0][2] - c[2][0]) / s,
                (c[1][0] - c[0][1]) / s,
            ];
        } else {
            let mut i = 0;
            if c[1][1] > c[i][i] {
                i = 1;
            }
            if c[2][2] > c[i][i] {
                i = 2;
            }
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let s = 2. * crate::float::sqrtf(1. + c[i][i] - c[j][j] - c[k][k]);
            q[0] = (c[k][j] - c[j][k]) / s;
            q[i + 1] = 0.25 * s;
            q[j + 1] = (c[j][i] + c[i][j]) / s;
            q[k + 1] = (c[k][i] + c[i][k]) / s;
        }
        Self::new(q)
    }
    pub fn rotate(&self, vector: Vector3<From>) -> Vector3<To> {
        Vector3::new(mat_vec(self.matrix(), vector.components))
    }
    pub fn inverse(&self) -> Rotation<From, To> {
        let q = self.quaternion;
        Rotation {
            quaternion: [q[0], -q[1], -q[2], -q[3]],
            frames: PhantomData,
        }
    }
    pub fn compose<Source>(&self, rhs: &Rotation<From, Source>) -> Rotation<To, Source> {
        let q = quaternion_product(self.quaternion, rhs.quaternion);
        // Products of valid unit quaternions have finite nonzero norm.
        let norm = crate::float::sqrtf(q.iter().map(|x| x * x).sum());
        Rotation {
            quaternion: q.map(|x| x / norm),
            frames: PhantomData,
        }
    }
    pub(crate) fn corrected(&self, angle: [f32; 3]) -> Self {
        if angle == [0.; 3] {
            // Exp(0) is exactly identity; preserve an uncorrected rotation exactly.
            return Self {
                quaternion: self.quaternion,
                frames: PhantomData,
            };
        }
        let q = quaternion_product(rotation_vector_quaternion(angle), self.quaternion);
        let norm = crate::float::sqrtf(q.iter().map(|x| x * x).sum());
        Self {
            quaternion: q.map(|x| x / norm),
            frames: PhantomData,
        }
    }
}

pub type Mat3 = [[f32; 3]; 3];
pub const IDENTITY3: Mat3 = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
pub const EARTH_RATE: [f32; 3] = [0.0, 0.0, 7.292_115e-5];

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
    let (slat, clat) = (libm::sin(latitude_rad), libm::cos(latitude_rad));
    let (slon, clon) = (libm::sin(longitude_rad), libm::cos(longitude_rad));
    let n = WGS84_A / crate::float::sqrt(1. - WGS84_E2 * slat * slat);
    let p = Position::new([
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
    let [x, y, z] = position.components;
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
    let mut latitude = libm::atan2(z, p * (1. - WGS84_E2));
    // Fixed work and a bounded error for the terrestrial navigation domain.
    // Latitude iteration has contraction approximately e^2 near the surface.
    for _ in 0..8 {
        let sin_latitude = libm::sin(latitude);
        let n = WGS84_A / crate::float::sqrt(1. - WGS84_E2 * sin_latitude * sin_latitude);
        latitude = libm::atan2(z + WGS84_E2 * n * sin_latitude, p);
    }
    let (s, c) = (libm::sin(latitude), libm::cos(latitude));
    let n = WGS84_A / crate::float::sqrt(1. - WGS84_E2 * s * s);
    // Projection along the ellipsoid normal remains well behaved at the poles.
    let height = p * c + z * s - n * (1. - WGS84_E2 * s * s);
    let result = [latitude, libm::atan2(y, x), height];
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
        libm::sin(latitude_rad) as f32,
        libm::cos(latitude_rad) as f32,
    );
    let (slon, clon) = (
        libm::sin(longitude_rad) as f32,
        libm::cos(longitude_rad) as f32,
    );
    Rotation::from_matrix([
        [-slat * clon, -slon, -clat * clon],
        [-slat * slon, clon, -clat * slon],
        [clat, 0., -slat],
    ])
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
    let f = specific_force.components;
    let scale = f.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    if scale == 0. {
        return None;
    }
    let fs = f.map(|x| x / scale);
    let norm = crate::float::sqrtf(dot(fs, fs));
    let down = fs.map(|x| -x / norm);
    let roll = libm::atan2f(down[1], down[2]);
    let pitch = libm::atan2f(-down[0], crate::float::hypotf(down[1], down[2]));
    let qz = rotation_vector_quaternion([0., 0., sensor_yaw_rad]);
    let qy = rotation_vector_quaternion([0., pitch, 0.]);
    let qx = rotation_vector_quaternion([roll, 0., 0.]);
    Rotation::new(quaternion_product(quaternion_product(qz, qy), qx))
}

pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    core::array::from_fn(|i| a[i] + b[i])
}
pub(crate) fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    core::array::from_fn(|i| a[i] - b[i])
}
pub(crate) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(crate) fn skew(a: [f32; 3]) -> Mat3 {
    [[0., -a[2], a[1]], [a[2], 0., -a[0]], [-a[1], a[0], 0.]]
}
pub(crate) fn transpose(a: Mat3) -> Mat3 {
    core::array::from_fn(|i| core::array::from_fn(|j| a[j][i]))
}
pub(crate) fn mat_vec(a: Mat3, b: [f32; 3]) -> [f32; 3] {
    a.map(|r| dot(r, b))
}
pub(crate) fn mat_mul(a: Mat3, b: Mat3) -> Mat3 {
    core::array::from_fn(|i| core::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
pub(crate) fn mat_add(a: Mat3, b: Mat3) -> Mat3 {
    core::array::from_fn(|i| core::array::from_fn(|j| a[i][j] + b[i][j]))
}
pub(crate) fn scale(a: Mat3, s: f32) -> Mat3 {
    a.map(|r| r.map(|v| v * s))
}

pub(crate) fn quaternion_product(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let av = [a[1], a[2], a[3]];
    let bv = [b[1], b[2], b[3]];
    let c = cross(av, bv);
    [
        a[0] * b[0] - dot(av, bv),
        a[0] * b[1] + b[0] * a[1] + c[0],
        a[0] * b[2] + b[0] * a[2] + c[1],
        a[0] * b[3] + b[0] * a[3] + c[2],
    ]
}

pub(crate) fn rotation_vector_quaternion(a: [f32; 3]) -> [f32; 4] {
    let t2 = dot(a, a);
    let (c, s) = if t2 < 1e-6 {
        (
            1. - t2 / 8. + t2 * t2 / 384.,
            0.5 - t2 / 48. + t2 * t2 / 3840.,
        )
    } else {
        let t = crate::float::sqrtf(t2);
        (libm::cosf(t / 2.), libm::sinf(t / 2.) / t)
    };
    [c, s * a[0], s * a[1], s * a[2]]
}

pub(crate) fn rotation_matrix(q: [f32; 4]) -> Mat3 {
    let v = [q[1], q[2], q[3]];
    let s = skew(v);
    let d = q[0] * q[0] - dot(v, v);
    core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            (if i == j { d } else { 0. }) + 2. * v[i] * v[j] + 2. * q[0] * s[i][j]
        })
    })
}

/// Derivative of the homogeneous quaternion rotation C(q)a, before normalization.
pub(crate) fn rotation_derivative(q: [f32; 4], a: [f32; 3]) -> [[f32; 4]; 3] {
    let v = [q[1], q[2], q[3]];
    let c = cross(v, a);
    let va = dot(v, a);
    let sa = skew(a);
    core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            if j == 0 {
                2. * (q[0] * a[i] + c[i])
            } else {
                let k = j - 1;
                2. * ((if i == k { va } else { 0. }) + v[i] * a[k] - a[i] * v[k] - q[0] * sa[i][k])
            }
        })
    })
}

pub(crate) fn left_lift(q: [f32; 4], a: [f32; 3]) -> [f32; 4] {
    let v = [q[1], q[2], q[3]];
    let c = cross(v, a);
    [
        -0.5 * dot(v, a),
        0.5 * (q[0] * a[0] - c[0]),
        0.5 * (q[0] * a[1] - c[1]),
        0.5 * (q[0] * a[2] - c[2]),
    ]
}
pub(crate) fn left_project(q: [f32; 4], d: [f32; 4]) -> [f32; 3] {
    let v = [q[1], q[2], q[3]];
    let dv = [d[1], d[2], d[3]];
    let c = cross(v, dv);
    core::array::from_fn(|i| 2. * (-v[i] * d[0] + q[0] * dv[i] + c[i]))
}
/// Derivative of a fixed quaternion normalization, shared by all input columns.
/// The raw quaternion must have passed `Rotation::new` validation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuaternionNormalization {
    scale: f32,
    norm: f32,
    unit: [f32; 4],
}

impl QuaternionNormalization {
    pub(crate) fn new(raw: [f32; 4]) -> Self {
        let scale = raw.iter().fold(0.0_f32, |a, x| a.max(x.abs()));
        let scaled = raw.map(|x| x / scale);
        let norm = crate::float::sqrtf(scaled.iter().map(|x| x * x).sum());
        Self {
            scale,
            norm,
            unit: scaled.map(|x| x / norm),
        }
    }

    pub(crate) fn apply(&self, d: [f32; 4]) -> [f32; 4] {
        // Match Rotation::new's stable normalization. Scaling the direction as
        // well preserves finite, large raw quaternions without forming 1/|q|.
        let direction = d.map(|x| x / self.scale);
        let projection = (0..4).map(|i| self.unit[i] * direction[i]).sum::<f32>();
        core::array::from_fn(|i| (direction[i] - self.unit[i] * projection) / self.norm)
    }
}

pub(crate) fn left_jacobian(a: [f32; 3]) -> Mat3 {
    let t2 = dot(a, a);
    let (b, c) = if t2 < 1.0 {
        // Terms through theta^8 keep truncation below f32 roundoff here;
        // direct 1-cos(theta) and theta-sin(theta) lose small-angle precision.
        (
            0.5 + t2 * (-1. / 24. + t2 * (1. / 720. + t2 * (-1. / 40_320. + t2 / 3_628_800.))),
            1. / 6.
                + t2 * (-1. / 120. + t2 * (1. / 5_040. + t2 * (-1. / 362_880. + t2 / 39_916_800.))),
        )
    } else {
        let t = crate::float::sqrtf(t2);
        let half_sin = libm::sinf(0.5 * t);
        (
            2. * half_sin * half_sin / t2,
            (t - libm::sinf(t)) / (t2 * t),
        )
    };
    let s = skew(a);
    mat_add(IDENTITY3, mat_add(scale(s, b), scale(mat_mul(s, s), c)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_composition_and_left_lift() {
        let r = Rotation::<Ecef, Sensor>::new([0.7, 0.2, -0.3, 0.6]).unwrap();
        let identity = r.compose(&r.inverse()).quaternion();
        assert!((identity[0] - 1.).abs() < 2e-7);
        let a = [0.2, -0.4, 0.3];
        let d = left_lift(r.quaternion(), a);
        let restored = left_project(r.quaternion(), d);
        for i in 0..3 {
            assert!((restored[i] - a[i]).abs() < 2e-7);
        }
        assert!(Rotation::<Ecef, Sensor>::new([0.; 4]).is_none());
    }
    #[test]
    fn normalization_derivative_matches_real_model_across_finite_scales() {
        let raw = [0.3_f32, -0.4, 0.5, 0.6];
        let direction = [0.7_f32, 0.2, -0.5, 0.1];
        let norm = raw
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        let q = raw.map(|x| f64::from(x) / norm);
        let projection = (0..4).map(|i| q[i] * f64::from(direction[i])).sum::<f64>();
        let expected: [f64; 4] =
            core::array::from_fn(|i| (f64::from(direction[i]) - q[i] * projection) / norm);
        // Jointly scaling a quaternion and its direction leaves the derivative
        // of normalization unchanged, including the ordinary unit-scale case.
        for scale in [1e-30_f32, 1.0, 1e30] {
            let actual = QuaternionNormalization::new(raw.map(|x| scale * x))
                .apply(direction.map(|x| scale * x));
            for i in 0..4 {
                assert!(actual[i].is_finite());
                assert!((f64::from(actual[i]) - expected[i]).abs() < 3e-7);
            }
        }
    }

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
                specific_force: [0.0; 3],
                angular_rate: [0.0, 0.0, rate],
            };
            let prediction = Prediction::new(&state, input, 0.01).unwrap();
            // Both angular rates are along ECEF Z, so left yaw commutes with
            // every integration stage. Its derivative is one, irrespective
            // of the input magnitude; floating overflow must not make it zero.
            assert!((prediction.transition[8][8] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn matrix_conversion_rejects_non_rotations_and_handles_half_turns() {
        for axis in 0..3 {
            let mut quaternion = [0.; 4];
            quaternion[axis + 1] = 1.;
            let rotation = Rotation::<Car, Sensor>::new(quaternion).unwrap();
            let recovered = Rotation::<Car, Sensor>::from_matrix(rotation.matrix()).unwrap();
            assert_eq!(recovered.matrix(), rotation.matrix());
        }
        assert!(
            Rotation::<Car, Sensor>::from_matrix([[1., 0., 0.], [0., 1., 0.], [0., 0., -1.]])
                .is_none()
        );
        assert!(
            Rotation::<Car, Sensor>::from_matrix([[1., 0.1, 0.], [0., 1., 0.], [0., 0., 1.]])
                .is_none()
        );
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
        let pole = ecef_to_geodetic(Position::new([0., 0., WGS84_A * (1. - WGS84_F)])).unwrap();
        assert_eq!(pole, [core::f64::consts::FRAC_PI_2, 0., 0.]);
        let north = ned_to_ecef(0., 0.)
            .unwrap()
            .rotate(Vector3::new([1., 0., 0.]));
        for (actual, expected) in north.components.into_iter().zip([0., 0., 1.]) {
            assert!((actual - expected).abs() < 2e-7);
        }
    }
    #[test]
    fn gravity_seed_uses_upward_specific_force_and_external_yaw() {
        let qz = rotation_vector_quaternion([0., 0., 0.7]);
        let qy = rotation_vector_quaternion([0., -0.2, 0.]);
        let qx = rotation_vector_quaternion([0.4, 0., 0.]);
        let truth =
            Rotation::<Ned, Sensor>::new(quaternion_product(quaternion_product(qz, qy), qx))
                .unwrap();
        let force = truth.inverse().rotate(Vector3::new([0., 0., -9.8]));
        let seeded = gravity_alignment(force, 0.7).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((truth.matrix()[i][j] - seeded.matrix()[i][j]).abs() < 3e-7);
            }
        }
    }
}
