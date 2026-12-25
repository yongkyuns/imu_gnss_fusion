//! OAN-convention inertial/GNSS navigation with an ECEF nominal state.
//!
//! Position and epochs retain double precision. Local errors, rotations,
//! Jacobians and covariance use single precision. The core processes
//! each physical IMU aperture once, jointly with observations using that sample.

pub mod config;
pub mod covariance;
mod dense;
pub mod estimation;
mod filter;
pub mod geodetic;
pub mod initialization;
pub mod measurement;
pub mod prediction;
pub mod state;

pub use config::{
    CalibrationPolicy, FilterConfig, InnovationGates, MeasurementCovariance, NoiseModel,
    SpectralDensity,
};
pub use dense::DenseCovariance;
pub use filter::{
    ConstraintValidity, FilterError, GnssObservation, ImuInterval, NavigationFilter,
    NavigationSnapshot, Observations, Phase, StepReport, VelocityProjection,
};
#[cfg(feature = "diagnostic-innovations")]
pub use filter::{GaussMarkovNhcConfig, GaussMarkovNhcSnapshot};
pub use state::{ERROR_DIM, NominalState};
