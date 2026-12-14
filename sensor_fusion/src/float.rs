//! Platform math selection and scale-safe single-precision norms. Embedded
//! builds retain portable square roots; callers linking std use its intrinsics.

#[cfg(not(feature = "std"))]
pub(crate) use libm::{hypot, sqrt, sqrtf};

pub(crate) use stack_algebra::hypot_f32 as hypotf;

#[cfg(feature = "std")]
mod platform {
    #[inline]
    pub(crate) fn sqrtf(value: f32) -> f32 {
        value.sqrt()
    }

    #[inline]
    pub(crate) fn sqrt(value: f64) -> f64 {
        value.sqrt()
    }

    #[inline]
    pub(crate) fn hypot(x: f64, y: f64) -> f64 {
        x.hypot(y)
    }
}

#[cfg(feature = "std")]
pub(crate) use platform::{hypot, sqrt, sqrtf};
