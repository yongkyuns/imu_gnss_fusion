#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use stack_algebra::Float as _;

/// Exact OU endpoint and angle-integral noise factor for one aperture. The
/// two process columns are shared by the endpoint and the window integral.
pub(super) fn axis_aperture(dt: f32, tau: f32, sigma: f32) -> (f32, f32, [[f32; 2]; 2]) {
    let (h, t, s) = (f64::from(dt), f64::from(tau), f64::from(sigma));
    let r = h / t;
    let u = -(-r).exp_m1();
    let vn = s * s * u * (2. - u);
    let cross = s * s * t * u * u;
    // For tiny apertures, use the integral of (1-exp(-x))²'s series to
    // avoid cancellation of three nearly equal terms in its variance.
    let shape = if r < 0.01 {
        r.powi(3) / 3. - r.powi(4) / 4. + 7. * r.powi(5) / 60. - r.powi(6) / 24.
    } else {
        r - 2. * u + 0.5 * u * (2. - u)
    };
    let vi = 2. * s * s * t * t * shape;
    let end_noise = vn.sqrt();
    let shared = if end_noise > 0. {
        cross / end_noise
    } else {
        0.
    };
    let integral_noise = (vi - shared * shared).max(0.).sqrt();
    (
        (1. - u) as f32,
        (t * u) as f32,
        [
            [end_noise as f32, 0.],
            [shared as f32, integral_noise as f32],
        ],
    )
}

/// The fitted time constants have dt/tau below 0.25. Use cancellation-free
/// Taylor polynomials in that range, whose truncation errors are below f32
/// precision, and the double-precision formula outside it.
#[cfg(feature = "schmidt-turn")]
pub(super) fn compact_axis_aperture(dt: f32, tau: f32, sigma: f32) -> (f32, f32, [[f32; 2]; 2]) {
    let r = dt / tau;
    if r > 0.25 || r < 1e-4 {
        return axis_aperture(dt, tau, sigma);
    }
    let u = r
        * (1.
            + r * (-0.5
                + r * (1. / 6.
                    + r * (-1. / 24.
                        + r * (1. / 120. + r * (-1. / 720. + r * (1. / 5040. - r / 40320.)))))));
    let shape = r
        * r
        * r
        * (1. / 3.
            + r * (-1. / 4.
                + r * (7. / 60.
                    + r * (-1. / 24.
                        + r * (31. / 2520.
                            + r * (-1. / 320. + r * (127. / 181440. - r * 17. / 120960.)))))));
    let end = (u * (2. - u)).sqrt();
    let shared = u * u / end;
    let integral = (2. * shape - shared * shared).max(0.).sqrt();
    (
        1. - u,
        tau * u,
        [
            [sigma * end, 0.],
            [sigma * tau * shared, sigma * tau * integral],
        ],
    )
}

#[cfg(all(test, feature = "schmidt-turn"))]
#[test]
fn compact_moments_match_double_precision_aperture() {
    for tau in [0.04, 0.42, 1.03, 10.] {
        for i in 1..1001 {
            let dt = i as f32 * 0.0001;
            for sigma in [0., 0.05, 0.2] {
                let a = axis_aperture(dt, tau, sigma);
                let b = compact_axis_aperture(dt, tau, sigma);
                for (a, b) in [a.0, a.1, a.2[0][0], a.2[1][0], a.2[1][1]]
                    .into_iter()
                    .zip([b.0, b.1, b.2[0][0], b.2[1][0], b.2[1][1]])
                {
                    assert!(
                        (a - b).abs() <= 3e-6 * a.abs().max(1e-12),
                        "dt={dt} tau={tau} sigma={sigma}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
