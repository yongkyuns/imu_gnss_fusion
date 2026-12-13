//! A time-averaged specific-force hypothesis for initial mount tilt.
//!
//! Gravity dominance is an assumption, not a stationary-motion classification.
//! The seed retains a broad tilt prior; turn-gyro observations establish readiness.

pub(crate) const GRAVITY_SEED_WINDOW_S: f32 = 1.0;

#[derive(Debug, Clone, Default)]
pub(crate) struct GravitySeed {
    start_t_s: Option<f32>,
    previous_t_s: f32,
    previous_f_b: [f32; 3],
    integral_f_b: [f32; 3],
}

impl GravitySeed {
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Integrates raw specific force over one second, clipping the final
    /// trapezoid to the exact window endpoint. Invalid or discontinuous samples
    /// cannot bridge separate observation windows.
    pub(crate) fn update(&mut self, t_s: f32, f_b: [f32; 3]) -> Option<[f32; 3]> {
        if !t_s.is_finite() || !f_b.iter().all(|v| v.is_finite()) {
            self.reset();
            return None;
        }
        if let Some(start_t_s) = self.start_t_s {
            let dt = t_s - self.previous_t_s;
            if dt > 0.0 && dt <= GRAVITY_SEED_WINDOW_S {
                let used_dt = dt.min(start_t_s + GRAVITY_SEED_WINDOW_S - self.previous_t_s);
                let fraction = used_dt / dt;
                for (i, current) in f_b.iter().copied().enumerate() {
                    let previous = self.previous_f_b[i];
                    let endpoint = previous + fraction * (current - previous);
                    self.integral_f_b[i] += (0.5 * previous + 0.5 * endpoint) * used_dt;
                }
                self.previous_t_s = t_s;
                self.previous_f_b = f_b;
                if t_s < start_t_s + GRAVITY_SEED_WINDOW_S {
                    return None;
                }
                let mean = self.integral_f_b.map(|v| v / GRAVITY_SEED_WINDOW_S);
                self.reset();
                return super::vec3_normalize(mean).map(|_| mean);
            }
            self.reset();
        }
        self.start_t_s = Some(t_s);
        self.previous_t_s = t_s;
        self.previous_f_b = f_b;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_time_average_is_independent_of_sample_spacing() {
        for times in [
            &[0.0, 0.25, 0.5, 0.75, 1.0][..],
            &[0.0, 0.1, 0.4, 0.9, 1.2][..],
            &[0.0, 0.7, 1.3][..],
        ] {
            let mut seed = GravitySeed::default();
            let mut mean = None;
            for &t_s in times {
                mean = seed.update(t_s, [t_s, 2.0 * t_s, -9.80665]);
            }
            let mean = mean.unwrap();
            for (actual, expected) in mean.into_iter().zip([0.5, 1.0, -9.80665]) {
                assert!((actual - expected).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn invalid_or_discontinuous_samples_restart_the_observation_window() {
        let f_b = [0.0, 0.0, -9.80665];
        for times in [
            &[0.0, 0.5, 3.0, 3.5, 4.0][..],
            &[0.0, 0.5, 0.25, 0.75, 1.25][..],
            &[0.0, 0.5, f32::NAN, 4.0, 4.5, 5.0][..],
        ] {
            let mut seed = GravitySeed::default();
            for &t_s in &times[..times.len() - 1] {
                assert!(seed.update(t_s, f_b).is_none());
            }
            assert_eq!(seed.update(*times.last().unwrap(), f_b), Some(f_b));
        }
    }

    #[test]
    fn invalid_force_and_unnormalizable_mean_do_not_produce_a_seed() {
        let mut seed = GravitySeed::default();
        assert!(seed.update(0.0, [0.0; 3]).is_none());
        assert!(seed.update(1.0, [0.0; 3]).is_none());
        assert!(seed.update(2.0, [f32::NAN, 0.0, -9.80665]).is_none());
        assert!(seed.update(3.0, [0.0, 0.0, -9.80665]).is_none());
        assert_eq!(
            seed.update(4.0, [0.0, 0.0, -9.80665]),
            Some([0.0, 0.0, -9.80665])
        );
    }
}
