//! Platform math selection and scale-safe single-precision norms. Embedded
//! builds retain portable square roots; callers linking std use its intrinsics.

#[cfg(not(feature = "std"))]
pub(crate) use libm::{hypot, sqrt, sqrtf};

/// Euclidean norm without overflowing or underflowing the squared components.
/// All arithmetic stays in f32, including when used by startup Givens rotations.
/// Infinity takes precedence over NaN, as in the standard hypot operation.
#[inline]
pub(crate) fn hypotf(x: f32, y: f32) -> f32 {
    let x = x.abs();
    let y = y.abs();
    if x.is_infinite() || y.is_infinite() {
        return f32::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    let (largest, smallest) = if x >= y { (x, y) } else { (y, x) };
    if smallest == 0. {
        return largest;
    }
    // Powers of two change only the exponent. Scaling the largest component
    // into this range makes its square normal and the sum finite. A much
    // smaller component may underflow only when it cannot affect the result.
    const LARGE: f32 = f32::from_bits((127 + 60) << 23);
    const SMALL: f32 = f32::from_bits((127 - 60) << 23);
    const UP: f32 = f32::from_bits((127 + 90) << 23);
    const DOWN: f32 = f32::from_bits((127 - 90) << 23);
    let (scale, restore) = if largest > LARGE {
        (DOWN, UP)
    } else if largest < SMALL {
        (UP, DOWN)
    } else {
        (1., 1.)
    };
    let a = largest * scale;
    let b = smallest * scale;
    restore * sqrtf(a * a + b * b)
}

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

#[cfg(test)]
mod tests {
    use super::hypotf;

    #[test]
    fn single_precision_norm_handles_special_values() {
        assert_eq!(hypotf(-0., 0.).to_bits(), 0.0_f32.to_bits());
        assert_eq!(hypotf(-3., 4.), 5.);
        assert_eq!(hypotf(f32::MAX, 0.), f32::MAX);
        assert_eq!(hypotf(f32::INFINITY, f32::NAN), f32::INFINITY);
        assert_eq!(hypotf(f32::NAN, f32::NEG_INFINITY), f32::INFINITY);
        assert!(hypotf(f32::NAN, 1.).is_nan());
        assert!(hypotf(1., f32::NAN).is_nan());
    }

    #[test]
    fn single_precision_norm_matches_wide_reference_across_scales() {
        fn check(x: f32, y: f32) {
            let expected = libm::hypot(f64::from(x), f64::from(y)) as f32;
            let actual = hypotf(x, y);
            assert!(
                actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                "hypot({x}, {y}) = {actual}, reference {expected}"
            );
        }
        let values = [
            0.,
            f32::from_bits(1),
            f32::from_bits(2),
            f32::from_bits(3),
            f32::MIN_POSITIVE,
            1e-30,
            1e-20,
            1e-10,
            1.,
            1e10,
            1e20,
            1e30,
            f32::MAX / 2.,
            f32::MAX,
        ];
        for x in values {
            for y in values {
                check(x, y);
                check(-x, -y);
            }
        }
        // Deterministic bit patterns cover normal and subnormal magnitudes,
        // large exponent differences and values close to equal components.
        let mut bits = 0x7135_9bdf_u32;
        for _ in 0..50_000 {
            bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = f32::from_bits(bits & 0x7f7f_ffff);
            bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let y = f32::from_bits(bits & 0x7f7f_ffff);
            check(x, y);
            check(x, f32::from_bits(x.to_bits().saturating_sub(1)));
        }
    }
}
