//! Typed streaming inputs, configuration and public navigation outputs.
use crate::diagnostics::FusionState;
use crate::navigation::geodetic::{Car, Ned, Sensor};
use crate::navigation::measurement::Geometry;
use crate::navigation::{
    self, CalibrationPolicy, FilterConfig, InnovationGates, NoiseModel, SpectralDensity,
};
use stack_algebra::robotics::{Point3, Rotation, Vector3};
use stack_algebra::{Matrix, Vector, vector};

pub const GNSS_EVENT_POSITION_REJECTED: u32 = 1;
pub const GNSS_EVENT_VELOCITY_REJECTED: u32 = 2;

#[derive(Clone, Copy, Debug)]
pub struct ImuSample {
    /// End of the physical interval mean, continuous seconds (not civil UTC).
    pub t_s: f64,
    pub gyro_radps: Vector3<Sensor>,
    pub accel_mps2: Vector3<Sensor>,
}
#[derive(Clone, Copy, Debug)]
pub struct GnssSample {
    /// Receiver acquisition timestamp; packet arrival latency is separate.
    pub t_s: f64,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub height_m: f64,
    /// Measured NED velocity. Unobserved components may be NaN.
    /// Even when the likelihood is unavailable, finite measured horizontal
    /// speed is used to qualify stationary startup. Unknown speed must be NaN,
    /// never a zero placeholder; zero means a measured stopped vehicle.
    pub vel_ned_mps: Vector3<Ned>,
    pub velocity_mode: VelocityMode,
    pub pos_std_m: Vector<3>,
    pub vel_std_mps: Vector<3>,
    /// Supplied velocity covariance overrides the diagonal standard deviations.
    /// Only the selected dimensions are read; absent components may be NaN.
    pub velocity_covariance_ned: Option<Matrix<3, 3>>,
    /// Independent car heading, if available (for example dual-antenna heading).
    /// Ordinary GNSS course is not heading at rest and must not be supplied here.
    pub heading_rad: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VelocityMode {
    ThreeDimensional,
    Horizontal,
    /// No velocity likelihood. Measured raw horizontal speed, if known, may
    /// still qualify stationary startup; unknown speed must remain NaN.
    Unavailable,
}

#[derive(Clone, Copy, Debug)]
pub enum MountMode {
    /// Gravity supplies sensor tilt; matched IMU/GNSS velocity increments
    /// determine sensor yaw before the local navigation filter is created.
    Auto,
    /// Sensor-to-car q_cs, scalar-first Hamilton; never the inverse rotation.
    Manual(Rotation<Car, Sensor>),
}

/// Velocity alone leaves the car's forward direction ambiguous by 180 degrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitialTravelDirection {
    Forward,
    Reverse,
}
#[derive(Clone, Copy, Debug)]
pub struct InitializationConfig {
    pub mount_mode: MountMode,
    pub gravity_duration_s: f32,
    pub max_stationary_speed_mps: f32,
    pub max_stationary_gyro_radps: f32,
    /// Squared Mahalanobis limit for the change between disjoint quiet gyro
    /// means, using configured white intensity and bias random-walk intensity.
    /// A consistency check; constant or sufficiently slow body rotation can
    /// still be indistinguishable from gyro correction drift.
    pub stationary_gyro_change_gate: f32,
    pub max_gravity_error_mps2: f32,
    /// One-sigma residual acceleration during the independent gravity window.
    /// This physical uncertainty is separate from the stationarity gate above.
    pub gravity_residual_std_mps2: f32,
    /// Locally valid car-heading prior at stationary initialization, radians.
    /// With manual mounting this permits a stationary start; otherwise the
    /// initializer waits for a qualified motion span.
    pub heading_prior_rad: Option<f32>,
    /// Largest one-sigma yaw uncertainty admitted by motion alignment. The
    /// actual derived covariance is retained when the navigation state starts.
    pub motion_yaw_sigma_rad: f32,
    /// Maximum duration of one matched IMU/GNSS alignment span.
    pub motion_window_max_s: f32,
    /// Direction of the first motion used to identify the car's forward axis.
    pub initial_travel_direction: InitialTravelDirection,
    /// Independent startup standard deviations in the 21-coordinate block order.
    /// Position/velocity/car-attitude entries are in local NED; corrections in
    /// sensor axes and mounting entries in car axes. The initializer maps these
    /// to sensor-attitude ECEF errors and retains their induced correlations.
    /// GNSS and initialization geometry add their own induced correlations.
    pub prior_std: Vector<21>,
    pub delay_s: f32,
    pub antenna_height_m: f32,
    pub rear_axle_distance_m: f32,
    /// One-sigma limit for each of the two mounting tilt error coordinates.
    pub coarse_tilt_sigma_rad: f32,
    /// Independent one-sigma limit for the mounting yaw error coordinate.
    /// Unlike motion_yaw_sigma_rad, this gates completion, not filter startup.
    pub coarse_yaw_sigma_rad: f32,
    /// Accepted gyro-turn excitation required for tilt readiness.
    pub minimum_turn_angle_rad: f32,
}
#[derive(Clone, Copy, Debug)]
pub struct TimingConfig {
    /// Fixed buffering latency. Must cover positive clock offset and packet
    /// lateness; output epoch explicitly reports this intentional latency.
    pub buffer_latency_s: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct ConstraintPolicy {
    /// The deployment profile warrants negligible rear-axle slip/lift.
    pub rear_axle: bool,
    /// The deployment profile warrants negligible transverse car angular rate.
    pub gyro_turn: bool,
    pub min_turn_rate_radps: f32,
    /// Duration of the independent completed gyro window used to establish
    /// sustained rotation. Prediction and observations still use every raw IMU.
    pub turn_qualification_s: f32,
    /// Required distance from zero rotation, in projected standard deviations.
    pub turn_confidence_sigma: f32,
}
#[derive(Clone, Copy, Debug)]
pub struct HealthLimits {
    pub gnss_stale_s: f32,
    pub position_sigma_m: f32,
    pub velocity_sigma_mps: f32,
    pub attitude_sigma_rad: f32,
}
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub filter: FilterConfig,
    pub initialization: InitializationConfig,
    pub timing: TimingConfig,
    pub constraints: ConstraintPolicy,
    pub health: HealthLimits,
}

/// Baseline physical profile for the committed automotive recordings.
/// IMU white noise and gyro drift are bounded from raw quiet intervals; the
/// remaining priors and motion residuals require deployment characterization.
impl Default for Config {
    fn default() -> Self {
        let imu = SpectralDensity::diagonal(vector![1e-4; 1e-4; 1e-4; 1e-7; 1e-7; 1e-7])
            .expect("positive example intensity");
        let bias_clock =
            SpectralDensity::diagonal(vector![1e-10; 1e-10; 1e-10; 1e-9; 1e-9; 1e-9; 1e-10])
                .expect("positive example intensity");
        let rear_axle =
            SpectralDensity::diagonal(vector![0.05; 0.05]).expect("positive example intensity");
        let gyro_turn =
            SpectralDensity::diagonal(vector![1e-5; 1e-5]).expect("positive example intensity");
        Self {
            filter: FilterConfig {
                noise: NoiseModel {
                    imu,
                    bias_clock,
                    rear_axle,
                    gyro_turn,
                },
                geometry: Geometry::default(),
                gates: InnovationGates::probability_999(),
                calibration: CalibrationPolicy::estimate_all(),
                pseudo_measurement_stride: core::num::NonZeroU16::new(10).unwrap(),
                covariance_stride: core::num::NonZeroU16::new(5).unwrap(),
                max_interval_s: 0.1,
            },
            initialization: InitializationConfig {
                mount_mode: MountMode::Auto,
                gravity_duration_s: 1.0,
                max_stationary_speed_mps: 0.35,
                max_stationary_gyro_radps: 0.03,
                stationary_gyro_change_gate: 16.266237,
                max_gravity_error_mps2: 0.3,
                gravity_residual_std_mps2: 0.1,
                heading_prior_rad: None,
                motion_yaw_sigma_rad: 0.35,
                motion_window_max_s: 10.,
                initial_travel_direction: InitialTravelDirection::Forward,
                prior_std: vector![
                    10.; 10.; 15.; 1.; 1.; 1.; 0.09; 0.09; 0.18; 0.15; 0.15; 0.15; 0.002; 0.002;
                    0.002; 0.15; 0.15; 0.18; 0.01; 0.25; 0.5
                ],
                delay_s: 0.,
                antenna_height_m: 0.,
                rear_axle_distance_m: 0.,
                coarse_tilt_sigma_rad: 5.0_f32.to_radians(),
                coarse_yaw_sigma_rad: 8.0_f32.to_radians(),
                minimum_turn_angle_rad: 0.35,
            },
            timing: TimingConfig {
                buffer_latency_s: 0.1,
            },
            constraints: ConstraintPolicy {
                rear_axle: true,
                gyro_turn: true,
                min_turn_rate_radps: 0.03,
                turn_qualification_s: 1.,
                turn_confidence_sigma: 3.,
            },
            health: HealthLimits {
                gnss_stale_s: 5.,
                position_sigma_m: 30.,
                velocity_sigma_mps: 3.,
                attitude_sigma_rad: 0.2,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeError {
    Filter(navigation::FilterError),
    InvalidConfiguration,
    InvalidInput,
    NonMonotonicInput,
    BufferFull,
    ObservationTooLate,
    MultipleFixesInAperture,
    RequiresInitialization,
    ImuGap,
}
impl From<navigation::FilterError> for RuntimeError {
    fn from(error: navigation::FilterError) -> Self {
        Self::Filter(error)
    }
}

/// Current independent mounting alignment criteria, not a latched lifecycle state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlignmentReadiness {
    pub tilt_ready: bool,
    pub yaw_ready: bool,
}

impl AlignmentReadiness {
    pub fn coarse_ready(self) -> bool {
        self.tilt_ready && self.yaw_ready
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Update {
    pub state: FusionState,
    pub mount_ready: bool,
    pub mount_ready_changed: bool,
    pub navigation_usable: bool,
    pub navigation_started: bool,
    pub mount_q_cs: Option<Rotation<Car, Sensor>>,
    pub gnss_event_mask: u32,
    pub error: Option<RuntimeError>,
}

/// Nominal navigation output in the fixed initial NED frame.
///
/// This inexpensive snapshot contains no covariance calculations. Use it for
/// motion consumers; request [`NavigationSolution`] when uncertainty is needed.
#[derive(Clone, Copy, Debug)]
pub struct NavigationMotion {
    pub epoch_s: f64,
    pub position_ned_m: Point3<Ned>,
    pub velocity_n: Vector3<Ned>,
    pub q_nc: Rotation<Ned, Car>,
    pub mount_q_cs: Rotation<Car, Sensor>,
    pub accelerometer_correction: Vector3<Sensor>,
    pub gyro_correction: Vector3<Sensor>,
}

/// Presentation snapshot. Local position/velocity/attitude use the fixed initial
/// NED anchor; covariance is transformed with every cross-block retained.
/// This is computed on demand, not a second persistent navigation state.
#[derive(Clone, Copy, Debug)]
pub struct NavigationSolution {
    pub epoch_s: f64,
    pub position_ned_m: Point3<Ned>,
    pub velocity_n: Vector3<Ned>,
    pub q_nc: Rotation<Ned, Car>,
    pub mount_q_cs: Rotation<Car, Sensor>,
    pub accelerometer_correction: Vector3<Sensor>,
    pub gyro_correction: Vector3<Sensor>,
    pub covariance: Matrix<21, 21>,
}
