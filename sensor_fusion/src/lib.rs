//! Allocation-free IMU/GNSS navigation for a rigid land-vehicle installation.
//!
//! `navigation` contains the physical models and single-precision UDU estimator.
//! `SensorFusion` adds bounded timestamp buffering, one initialization prior and
//! geodetic input/output adapters. Configuration is injected at construction.
//! Rotations use OAN C_ab (b to a), sensor s and car c (forward/right/down).
//! Standard target math is enabled by default. Bare-metal consumers must select
//! `portable-math` explicitly when disabling the default `std` feature.
//! Navigation uses primitive floating-point methods; the portable build imports
//! the shared algebra `Float` trait for operations unavailable in `core`.
//! The opt-in `diagnostic-innovations` feature retains small pre-gate innovation
//! records for host consistency assessment; default builds do not store them.
#![no_std]
#![allow(clippy::needless_range_loop)]

#[cfg(feature = "std")]
extern crate std;

#[cfg(not(any(feature = "std", feature = "portable-math")))]
compile_error!("select the default `std` math backend or explicitly enable `portable-math`");

pub mod diagnostics;
mod fusion;
mod fusion_types;
mod mount_alignment;
pub mod navigation;

pub use diagnostics::*;
pub use fusion::SensorFusion;
pub use fusion_types::*;
