//! OAN-convention inertial/GNSS navigation with an ECEF nominal state.
//!
//! Position and epochs retain double precision. Local errors, rotations,
//! Jacobians and factored covariance use single precision. The core processes
//! each physical IMU aperture once, jointly with observations using that sample.

mod accumulation;
pub mod config;
pub mod covariance;
pub mod estimation;
mod filter;
pub mod initialization;
pub mod math;
pub mod measurement;
pub mod prediction;
pub mod state;

pub use accumulation::NavigationCovariance;
pub use config::{
    CalibrationPolicy, FilterConfig, InnovationGates, MeasurementCovariance, NoiseModel,
    SpectralDensity,
};
pub use filter::{
    ConstraintValidity, FilterError, GnssObservation, ImuInterval, NavigationFilter, Observations,
    Phase, StepReport, VelocityProjection,
};
pub use state::{ERROR_DIM, NominalState};
