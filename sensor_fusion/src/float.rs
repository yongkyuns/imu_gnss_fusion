//! One math selection shared with the algebra dependency. Standard target math
//! is the default; `portable-math` explicitly opts into the no_std fallback.

use stack_algebra::Float;

pub(crate) use stack_algebra::hypot_f32 as hypotf;

#[inline]
pub(crate) fn sqrtf(value: f32) -> f32 {
    <f32 as Float>::sqrt(value)
}

#[inline]
pub(crate) fn sqrt(value: f64) -> f64 {
    <f64 as Float>::sqrt(value)
}

#[inline]
pub(crate) fn hypot(x: f64, y: f64) -> f64 {
    <f64 as Float>::hypot(x, y)
}

#[inline]
pub(crate) fn sin(value: f64) -> f64 {
    <f64 as Float>::sin(value)
}

#[inline]
pub(crate) fn cos(value: f64) -> f64 {
    <f64 as Float>::cos(value)
}

#[inline]
pub(crate) fn atan2(y: f64, x: f64) -> f64 {
    <f64 as Float>::atan2(y, x)
}

#[inline]
pub(crate) fn atan2f(y: f32, x: f32) -> f32 {
    <f32 as Float>::atan2(y, x)
}

#[inline]
pub(crate) fn sincosf(value: f32) -> (f32, f32) {
    <f32 as Float>::sin_cos(value)
}
