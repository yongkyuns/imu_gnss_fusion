//! Allocation-free IMU/GNSS navigation for a rigid land-vehicle installation.
//!
//! `navigation` contains the physical models and single-precision UDU estimator.
//! `SensorFusion` adds bounded timestamp buffering, one initialization prior and
//! geodetic input/output adapters. Configuration is injected at construction.
//! Rotations use OAN C_ab (b to a), sensor s and car c (forward/right/down).
#![no_std]
#![allow(clippy::needless_range_loop)]

#[cfg(feature = "std")]
extern crate std;

pub mod diagnostics;
mod float;
mod fusion;
mod fusion_types;
pub mod navigation;

pub use diagnostics::*;
pub use fusion::SensorFusion;
pub use fusion_types::*;
