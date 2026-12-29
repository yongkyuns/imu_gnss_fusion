//! Physical noise units and immutable construction configuration.
//!
//! A spectral density is a continuous covariance intensity, not a sample
//! variance. Receiver covariance is a per-fix quantity. Keeping these types
//! distinct prevents accidental multiplication by the GNSS update rate.

use super::covariance::{Factor, NumericalError, Udu};
use super::measurement::Geometry;
use super::state::ErrorIndex as E;
use stack_algebra::{Matrix, Vector};

/// Continuous white-noise intensity: E[w(t) w(t')^T] = Q delta(t-t').
#[derive(Clone, Copy, Debug)]
pub struct SpectralDensity<const N: usize>(Matrix<N, N>);

impl<const N: usize> SpectralDensity<N> {
    pub fn diagonal(intensities: Vector<N>) -> Result<Self, NumericalError> {
        Udu::from_diagonal(intensities).map(|factor| Self(factor.square_root()))
    }

    pub fn correlated(intensity: Matrix<N, N>) -> Result<Self, NumericalError> {
        Udu::from_covariance(&intensity).map(|factor| Self(factor.square_root()))
    }

    pub(crate) fn factor(&self) -> Matrix<N, N> {
        self.0
    }

    pub fn intensity(&self) -> Matrix<N, N> {
        self.0 * self.0.transpose()
    }
}

/// Covariance of one independent receiver solution; never scaled by fix rate.
#[derive(Clone, Copy, Debug)]
pub struct MeasurementCovariance<const N: usize>(Matrix<N, N>);

impl<const N: usize> MeasurementCovariance<N> {
    /// Construct from independent receiver-error columns without forming a
    /// potentially rank-deficient rotated covariance by subtraction.
    pub fn from_factor<const C: usize>(mut factor: Factor<N, C>) -> Result<Self, NumericalError> {
        Udu::from_full_factor_in_place(&mut factor).map(|factor| Self(factor.square_root()))
    }
    pub fn diagonal(variances: Vector<N>) -> Result<Self, NumericalError> {
        Udu::from_diagonal(variances).map(|factor| Self(factor.square_root()))
    }

    pub fn correlated(covariance: Matrix<N, N>) -> Result<Self, NumericalError> {
        Udu::from_covariance(&covariance).map(|factor| Self(factor.square_root()))
    }

    pub(crate) fn factor(&self) -> Matrix<N, N> {
        self.0
    }

    pub fn covariance(&self) -> Matrix<N, N> {
        self.0 * self.0.transpose()
    }
}

/// Independently characterized physical driving processes.
#[derive(Clone, Copy, Debug)]
pub struct NoiseModel {
    /// [specific force s(3), angular rate s(3)]; units m²/s³ and rad²/s.
    pub imu: SpectralDensity<6>,
    /// [accelerometer correction(3), gyro correction(3), clock(1)].
    /// Units m²/s⁵, rad²/s³, and seconds, respectively.
    pub bias_clock: SpectralDensity<7>,
    /// Rear-axle lateral/vertical velocity constraint intensity, m²/s.
    pub rear_axle: SpectralDensity<2>,
    /// Transverse car angular-rate constraint intensity, rad²/s.
    pub gyro_turn: SpectralDensity<2>,
}

/// Squared Mahalanobis limits on the original physical observation blocks.
#[derive(Clone, Copy, Debug)]
pub struct InnovationGates {
    pub gnss_position: f32,
    pub gnss_velocity: f32,
    pub gnss_horizontal_velocity: f32,
    pub rear_axle: f32,
    pub gyro_turn: f32,
}

impl InnovationGates {
    /// Chi-square 0.999 quantiles for blocks of 3,3,2,2 coordinates.
    pub const fn probability_999() -> Self {
        Self {
            gnss_position: 16.266_237,
            gnss_velocity: 16.266_237,
            gnss_horizontal_velocity: 13.815_511,
            rear_axle: 13.815_511,
            gyro_turn: 13.815_511,
        }
    }

    pub(crate) fn limits(self) -> [f32; 4] {
        [
            self.gnss_position,
            self.gnss_velocity,
            self.rear_axle,
            self.gyro_turn,
        ]
    }
}

/// A considered calibration parameter retains uncertainty but no mean gain.
#[derive(Clone, Copy, Debug)]
pub struct CalibrationPolicy {
    pub accelerometer_correction: bool,
    pub gyro_correction: bool,
    pub mounting: bool,
    pub time_offset: bool,
    pub antenna_height: bool,
    pub rear_axle_distance: bool,
}

impl CalibrationPolicy {
    pub const fn estimate_all() -> Self {
        Self {
            accelerometer_correction: true,
            gyro_correction: true,
            mounting: true,
            time_offset: true,
            antenna_height: true,
            rear_axle_distance: true,
        }
    }

    pub(crate) fn considered(self) -> [bool; 21] {
        let mut considered = [false; 21];
        considered[E::ACCEL_CORRECTION..E::GYRO_CORRECTION].fill(!self.accelerometer_correction);
        considered[E::GYRO_CORRECTION..E::MOUNT].fill(!self.gyro_correction);
        considered[E::MOUNT..E::DELAY].fill(!self.mounting);
        considered[E::DELAY] = !self.time_offset;
        considered[E::HEIGHT] = !self.antenna_height;
        considered[E::REAR_DISTANCE] = !self.rear_axle_distance;
        considered
    }
}

/// One immutable, validated profile, supplied when constructing a filter.
///
/// There is deliberately no sensor-specific default or hidden tuning multiplier.
/// The baseline bias model is a random walk. Rigid mounting and installed lengths
/// are constant parameters with finite prior uncertainty and no artificial drift.
#[derive(Clone, Copy, Debug)]
pub struct FilterConfig {
    pub noise: NoiseModel,
    pub geometry: Geometry,
    pub gates: InnovationGates,
    pub calibration: CalibrationPolicy,
    #[cfg(feature = "schmidt-turn")]
    pub schmidt_turn: Option<super::SchmidtTurnModel>,
    /// Apply eligible pseudo constraints once every N consumed IMU intervals.
    /// Their independent covariance uses the represented eligible duration.
    pub pseudo_measurement_stride: core::num::NonZeroU16,
    /// Maximum number of full, prediction-only apertures after the last committed covariance.
    /// A prediction or aided update clears the batch without changing the pseudo cadence.
    pub covariance_stride: core::num::NonZeroU16,
    /// Largest qualified physical aperture; samples beyond it are rejected.
    pub max_interval_s: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    InvalidIntervalLimit,
    InvalidGate,
    InvalidGeometry,
}

impl FilterConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        #[cfg(feature = "schmidt-turn")]
        if self.schmidt_turn.is_some_and(|model| !model.is_valid()) {
            return Err(ConfigError::InvalidGeometry);
        }
        if !self.gates.gnss_horizontal_velocity.is_finite()
            || self.gates.gnss_horizontal_velocity <= 0.
        {
            return Err(ConfigError::InvalidGate);
        }
        if !self.max_interval_s.is_finite() || self.max_interval_s <= 0.0 {
            return Err(ConfigError::InvalidIntervalLimit);
        }
        if self
            .gates
            .limits()
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err(ConfigError::InvalidGate);
        }
        if !self.geometry.antenna_fixed_car.is_finite()
            || !self.geometry.rear_fixed_car.is_finite()
            || self.geometry.antenna_fixed_car.z != 0.0
            || self.geometry.rear_fixed_car.x != 0.0
        {
            return Err(ConfigError::InvalidGeometry);
        }
        Ok(())
    }
}
