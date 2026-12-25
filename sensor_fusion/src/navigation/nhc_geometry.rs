//! Geometry sensitivity from preceding, disjoint IMU apertures. Instantaneous
//! white gyro noise must not appear in both the length regressor and residual.
use super::*;
use crate::navigation::geodetic::Sensor;
use crate::navigation::geodetic::{Car, skew};

const RATE_HISTORY_CAPACITY: usize = 256;
const RATE_HISTORY_SECONDS: f64 = 1.2;
#[derive(Clone, Copy, Debug, Default)]
struct RateSample {
    midpoint: f64,
    dt: f32,
    rate: Vector3<Sensor>,
    forward: ForwardSample,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ForwardSample {
    pub acceleration: f32,
    pub intensity: f32,
}

/// A local physical longitudinal-acceleration polynomial. Coefficients are
/// expressed at the current epoch in SI seconds.
#[derive(Clone, Copy, Debug)]
pub(super) struct ForwardTrend {
    acceleration: f32,
    slope: f32,
    curvature: f32,
    valid_for: f32,
}

impl ForwardTrend {
    pub fn integral(self, dt: f32) -> Option<f32> {
        let delta = dt * (self.acceleration + dt * (0.5 * self.slope + dt * self.curvature / 3.));
        (dt <= self.valid_for && delta.is_finite()).then_some(delta)
    }

    pub fn advance(self, dt: f32) -> Option<Self> {
        (dt < self.valid_for).then_some(Self {
            acceleration: self.acceleration + dt * (self.slope + dt * self.curvature),
            slope: self.slope + 2. * dt * self.curvature,
            valid_for: self.valid_for - dt,
            ..self
        })
    }
}

/// A bounded history of prediction-only gyro apertures. Select a local
/// polynomial using the known white-noise intensity and its lack of fit.
#[derive(Clone, Copy, Debug)]
pub(super) struct RateHistory {
    samples: [RateSample; RATE_HISTORY_CAPACITY],
    elapsed: f64,
    next: usize,
    count: usize,
}

impl Default for RateHistory {
    fn default() -> Self {
        Self {
            samples: [RateSample::default(); RATE_HISTORY_CAPACITY],
            elapsed: 0.,
            next: 0,
            count: 0,
        }
    }
}

impl RateHistory {
    pub fn record(
        &mut self,
        input: ImuInput,
        dt: f32,
        scheduled: bool,
        measured_dt: f32,
        receiver_observed: bool,
        forward: ForwardSample,
    ) {
        if dt != measured_dt {
            *self = Self::default();
            return;
        }
        let midpoint = self.elapsed + f64::from(dt) * 0.5;
        self.elapsed += f64::from(dt);
        if scheduled || receiver_observed {
            return;
        }
        self.samples[self.next] = RateSample {
            midpoint,
            dt,
            rate: input.angular_rate,
            forward,
        };
        self.next = (self.next + 1) % RATE_HISTORY_CAPACITY;
        self.count = (self.count + 1).min(RATE_HISTORY_CAPACITY);
    }

    fn sample(&self, age: usize) -> RateSample {
        self.samples[(self.next + RATE_HISTORY_CAPACITY - 1 - age) % RATE_HISTORY_CAPACITY]
    }

    /// The forward-speed change is inferred from completed physical IMU
    /// apertures, not from the high-rate corrections to the navigation state.
    pub fn predict_forward_trend(&self, next_dt: f32) -> Option<ForwardTrend> {
        let target = self.elapsed + 0.5 * f64::from(next_dt);
        let mut count = (0..self.count)
            .take_while(|&i| target - self.sample(i).midpoint <= RATE_HISTORY_SECONDS)
            .count();
        while count >= 6 {
            let span = target - self.sample(count - 1).midpoint;
            let mut normal = Matrix::<3, 3, f64>::zeros();
            let mut rhs = Vector::<3, f64>::zeros();
            let mut squares = 0.;
            let mut valid = true;
            for i in 0..count {
                let sample = self.sample(i);
                if !(sample.forward.intensity.is_finite() && sample.forward.intensity > 0.) {
                    valid = false;
                    break;
                }
                let u = (sample.midpoint - target) / span;
                let basis = Vector::from_array([1., u, u * u]);
                let weight = f64::from(sample.dt) / f64::from(sample.forward.intensity);
                let acceleration = f64::from(sample.forward.acceleration);
                normal += basis * basis.T() * weight;
                rhs += basis * (weight * acceleration);
                squares += weight * acceleration * acceleration;
            }
            if valid && let Ok(lu) = normal.try_partial_piv_lu() {
                let coefficient = lu.inverse() * rhs;
                let dof = (count - 3) as f64;
                let upper = dof * (1. - 2. / (9. * dof) + 3. * (2. / (9. * dof)).sqrt()).powi(3);
                if (squares - (0..3).map(|i| coefficient[i] * rhs[i]).sum::<f64>()).max(0.) <= upper
                {
                    let fit = ForwardTrend {
                        acceleration: coefficient[0] as f32,
                        slope: (coefficient[1] / span) as f32,
                        curvature: (coefficient[2] / span.powi(2)) as f32,
                        valid_for: (0.5 * span) as f32,
                    };
                    if [fit.acceleration, fit.slope, fit.curvature]
                        .iter()
                        .all(|x| x.is_finite())
                    {
                        return Some(fit);
                    }
                }
            }
            count /= 2;
        }
        None
    }

    pub fn predict(
        &self,
        next_dt: f32,
        white: &Matrix<6, 6>,
        stable: bool,
    ) -> Option<(Vector3<Sensor>, f32)> {
        let target = self.elapsed + 0.5 * f64::from(next_dt);
        let seconds = if stable { RATE_HISTORY_SECONDS } else { 1. };
        let capacity = if stable {
            self.count
        } else {
            self.count.min(128)
        };
        let limit = (0..capacity)
            .take_while(|&i| target - self.sample(i).midpoint <= seconds)
            .count();
        let intensity: [f64; 3] = core::array::from_fn(|axis| {
            (0..6)
                .map(|i| f64::from(white[(axis + 3, i)]).powi(2))
                .sum()
        });
        if stable {
            // Prefer the same polynomial order and physical support at
            // consecutive opportunities. Noise-driven changes of fit order
            // create artificial high-frequency lever-arm excitation.
            let mut count = limit;
            while count >= 6 {
                if let Some(candidate) = self.fit(target, count, 2, intensity) {
                    return Some(candidate);
                }
                count /= 2;
            }
        }
        let mut best: Option<(Vector3<Sensor>, f32)> = None;
        let mut count = limit;
        while count >= 6 {
            for degree in 0..=2 {
                if let Some(candidate) = self.fit(target, count, degree, intensity)
                    && best.is_none_or(|(_, variance)| candidate.1 < variance)
                {
                    best = Some(candidate);
                }
            }
            count /= 2;
        }
        best
    }

    fn fit(
        &self,
        target: f64,
        count: usize,
        degree: usize,
        intensity: [f64; 3],
    ) -> Option<(Vector3<Sensor>, f32)> {
        let span = target - self.sample(count - 1).midpoint;
        let mut normal = Matrix::<3, 3, f64>::zeros();
        let mut rhs = Matrix::<3, 3, f64>::zeros();
        let mut squares = [0.; 3];
        for i in 0..count {
            let sample = self.sample(i);
            let u = (sample.midpoint - target) / span;
            let basis = [
                1.,
                if degree >= 1 { u } else { 0. },
                if degree == 2 { u * u } else { 0. },
            ];
            let weight = f64::from(sample.dt);
            for j in 0..3 {
                for k in 0..3 {
                    normal[(j, k)] += weight * basis[j] * basis[k];
                    rhs[(j, k)] += weight * basis[j] * f64::from(sample.rate[k]);
                }
                squares[j] += weight * f64::from(sample.rate[j]).powi(2);
            }
        }
        for i in degree + 1..3 {
            normal[(i, i)] = 1.;
        }
        let inverse = normal.try_partial_piv_lu().ok()?.inverse();
        let coefficient = inverse * rhs;
        let dof = (count - degree - 1) as f64;
        // Upper chi-square tail approximation; the residual is normalized by
        // the aperture-mean gyro intensity, not a fitted or inflated noise.
        let upper = dof * (1. - 2. / (9. * dof) + 3. * (2. / (9. * dof)).sqrt()).powi(3);
        for axis in 0..3 {
            let explained = (0..3)
                .map(|i| coefficient[(i, axis)] * rhs[(i, axis)])
                .sum::<f64>();
            let residual = (squares[axis] - explained).max(0.);
            if residual > upper * intensity[axis] {
                return None;
            }
        }
        let rate = Vector3::from_array(core::array::from_fn(|axis| coefficient[(0, axis)] as f32));
        let variance = inverse[(0, 0)] as f32;
        (rate.is_finite() && variance.is_finite() && variance > 0.).then_some((rate, variance))
    }
}

/// Sufficient statistics for a duration-weighted affine fit in sensor axes.
/// The covariance of an aperture-mean gyro is Q/dt, hence its precision is
/// proportional to duration. No current-aperture sample enters the fit.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct GyroWindow {
    elapsed: f64,
    duration: f64,
    time_moment: f64,
    time_square: f64,
    rate_integral: [f64; 3],
    rate_time_integral: [f64; 3],
}

impl GyroWindow {
    pub fn record(
        &mut self,
        input: ImuInput,
        dt: f32,
        scheduled: bool,
        measured_dt: f32,
        receiver_observed: bool,
    ) {
        if scheduled || dt != measured_dt {
            *self = Self::default();
        }
        // A partial physical aperture is not an independent measured mean.
        if dt != measured_dt || scheduled {
            return;
        }
        let dt = f64::from(dt);
        let t = self.elapsed + 0.5 * dt;
        self.elapsed += dt;
        // Preserve the physical time coordinate but exclude apertures that
        // supplied receiver observations to the preceding likelihood.
        if receiver_observed {
            return;
        }
        self.duration += dt;
        self.time_moment += dt * t;
        self.time_square += dt * t * t;
        for axis in 0..3 {
            let rate = f64::from(input.angular_rate[axis]);
            self.rate_integral[axis] += dt * rate;
            self.rate_time_integral[axis] += dt * t * rate;
        }
    }

    /// Rate forecast at the midpoint of the following aperture and a scalar
    /// multiplier of the gyro white intensity giving its fit variance.
    pub fn predict(&self, next_dt: f32) -> Option<(Vector3<Sensor>, f32)> {
        if self.duration <= 0.0 {
            return None;
        }
        let mean_t = self.time_moment / self.duration;
        let m2 = self.time_square - self.time_moment * mean_t;
        let target = self.elapsed + f64::from(next_dt) * 0.5 - mean_t;
        let use_slope = m2 > f64::EPSILON * self.time_square;
        let scale = if use_slope {
            1. / self.duration + target * target / m2
        } else {
            1. / self.duration
        };
        let rate = core::array::from_fn(|axis| {
            let mean = self.rate_integral[axis] / self.duration;
            let slope = if use_slope {
                (self.rate_time_integral[axis] - self.time_moment * mean) / m2
            } else {
                0.
            };
            (mean + target * slope) as f32
        });
        Some((Vector3::from_array(rate), scale as f32))
    }

    /// Replace the derivative only where the independent window resolves a
    /// physical pitch/yaw rate. The actual NHC innovation and its shared gyro
    /// noise factor still use the measured current aperture.
    pub fn distance_sensitivity_for_rate(
        rate: Option<(Vector3<Sensor>, f32)>,
        prediction: &Prediction,
        prior: &DenseCovariance,
        white: &Matrix<6, 6>,
    ) -> [f32; 2] {
        let Some((rate, variance_scale)) = rate else {
            return [0.; 2];
        };
        let model = measurement::gyro_turn::rear_lever_rates(
            &prediction.start,
            ImuInput {
                angular_rate: rate,
                specific_force: prediction.input.specific_force,
            },
        );
        let Ok(state_variance) = prior.projected_variances(&model.h) else {
            return [0.; 2];
        };
        let projected_white = model.d * white;
        let qualified: [f32; 2] = core::array::from_fn(|axis| {
            let rate = model.value[axis] as f32;
            let noise_variance = (0..6)
                .map(|col| projected_white[(axis, col)].powi(2))
                .sum::<f32>()
                * variance_scale;
            // Prior calibration/attitude errors may correlate with the completed
            // gyro window. The sum of sigmas is a conservative bound.
            let sigma = state_variance[axis].sqrt() + noise_variance.sqrt();
            if rate.abs() > 3. * sigma { rate } else { 0. }
        });
        [-prediction.dt * qualified[1], prediction.dt * qualified[0]]
    }

    /// Conditional mounting linearization. Rear transverse velocity is the
    /// predicted colored residual, not the noisy current NHC prediction.
    /// -[v_I]x + [r]x[w]x = -[v_R]x + [w]x[r]x.
    pub fn mounting_sensitivity(
        raw_rate: Option<(Vector3<Sensor>, f32)>,
        prediction: &Prediction,
        geometry: &measurement::Geometry,
        integrated_residual: [f32; 2],
        forward_speed_offset: f32,
    ) -> Matrix<2, 3> {
        let raw_rate = raw_rate.map(|(rate, _)| rate);
        let lever = measurement::rear_lever(&prediction.start, geometry);
        let pose_kinematics = |state: &NominalState| {
            let rate = raw_rate.map_or(Vector3::<Car>::new(0., 0., 0.), |raw| {
                state.q_cs * (raw + state.b_omega - state.q_es.inverse() * EARTH_RATE)
            });
            let velocity = state.car_attitude().inverse() * state.v_e;
            ((velocity + rate.cross(&lever)).x, rate)
        };
        let (v0, w0) = pose_kinematics(&prediction.start);
        let (v1, w1) = pose_kinematics(&prediction.euler);
        let integrated_rate = (w0 + w1) * (0.5 * prediction.dt);
        let integrated_velocity = Vector::from_array([
            prediction.dt * (0.5 * (v0 + v1) + forward_speed_offset),
            integrated_residual[0],
            integrated_residual[1],
        ]);
        let mounting = -skew(&integrated_velocity)
            + skew(integrated_rate.as_vector()) * skew(lever.as_vector());
        Matrix::from_fn(|row, col| mounting[(row + 1, col)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(rate: [f32; 3]) -> ImuInput {
        ImuInput {
            angular_rate: Vector3::from_array(rate),
            specific_force: Vector3::new(0., 0., 0.),
        }
    }

    #[test]
    fn forward_trend_integrates_physical_acceleration_without_speed_corrections() {
        let mut history = RateHistory::default();
        let dt = 0.01_f32;
        let acceleration = |t: f32| 0.3 + 0.5 * t + 0.2 * t * t;
        for i in 0..100 {
            let scheduled = (i + 1) % 2 == 0;
            history.record(
                input([0.; 3]),
                dt,
                scheduled,
                dt,
                false,
                ForwardSample {
                    acceleration: if scheduled {
                        100.
                    } else {
                        acceleration((i as f32 + 0.5) * dt)
                    },
                    intensity: 1e-4,
                },
            );
        }
        let trend = history.predict_forward_trend(dt).unwrap();
        let start = 1.005;
        let integral = |t: f32| 0.3 * t + 0.25 * t * t + 0.2 * t.powi(3) / 3.;
        assert!(
            (trend.integral(0.1).unwrap() - (integral(start + 0.1) - integral(start))).abs() < 1e-5
        );
        assert!(trend.integral(2.).is_none());
    }

    #[test]
    fn historical_rate_fit_uses_only_prediction_apertures_and_resolves_curvature() {
        let mut history = RateHistory::default();
        let dt = 0.01_f32;
        let rate = |t: f32| [0.2 + 0.4 * t * t, -0.3 + t, 0.];
        let mut valid = 0;
        for i in 0..400 {
            let scheduled = (i + 1) % 10 == 0;
            let receiver = i == 49 || i == 81;
            let physical = rate((i as f32 + 0.5) * dt);
            history.record(
                input(if scheduled || receiver {
                    [100.; 3]
                } else {
                    physical
                }),
                dt,
                scheduled,
                dt,
                receiver,
                ForwardSample {
                    acceleration: 0.,
                    intensity: 1e-4,
                },
            );
            valid += usize::from(!scheduled && !receiver);
        }
        assert_eq!(history.count, valid.min(RATE_HISTORY_CAPACITY));
        let white = Matrix::from_diagonal([0.01, 0.01, 0.01, 1e-5, 1e-5, 1e-5]);
        let (estimate, variance) = history.predict(dt, &white, true).unwrap();
        let expected = rate(4.005);
        for axis in 0..3 {
            assert!((estimate[axis] - expected[axis]).abs() < 1e-5);
        }
        assert!(variance < 30.);
        history.record(
            input([0.; 3]),
            dt * 0.5,
            false,
            dt,
            false,
            ForwardSample::default(),
        );
        assert!(history.predict(dt, &white, true).is_none());
    }

    #[test]
    fn affine_rate_extrapolation_and_noise_variance_are_exact() {
        let mut window = GyroWindow::default();
        let dt = 0.01_f32;
        for i in 0..4 {
            let t = (i as f32 + 0.5) * dt;
            window.record(input([0.2 + 2. * t, -0.3 + t, 0.]), dt, false, dt, false);
        }
        let (rate, variance_factor) = window.predict(dt).unwrap();
        assert!((rate.x - (0.2 + 2. * 0.045)).abs() < 1e-6);
        assert!((rate.y - (-0.3 + 0.045)).abs() < 1e-6);
        // Weighted affine prediction at 0.045 from midpoints 0.005..0.035.
        assert!((variance_factor - 150.).abs() < 1e-3);
        // Start a new completed window without carrying old samples into it.
        window.record(input([0.1, 0.2, 0.3]), dt, true, dt, false);
        assert!(window.predict(dt).is_none());
        window.record(input([0.1, 0.2, 0.3]), dt, false, dt, false);
        let (rate, variance_factor) = window.predict(dt).unwrap();
        assert_eq!(rate.into_array(), [0.1, 0.2, 0.3]);
        assert!((variance_factor - 100.).abs() < 1e-4);
    }

    #[test]
    fn likelihood_apertures_are_excluded_without_compressing_time() {
        let mut window = GyroWindow::default();
        let dt = 0.01;
        // Scheduled NHC sample starts the next independent fit and contributes
        // no rate measurement. A receiver observation inside the window also
        // contributes no rate, but its elapsed time remains represented.
        window.record(input([100., 0., 0.]), dt, true, dt, false);
        assert!(window.predict(dt).is_none());
        window.record(input([1.005, 0., 0.]), dt, false, dt, false);
        window.record(input([100., 0., 0.]), dt, false, dt, true);
        window.record(input([1.025, 0., 0.]), dt, false, dt, false);
        let (rate, variance_factor) = window.predict(dt).unwrap();
        assert!((rate.x - 1.035).abs() < 1e-6);
        assert!((variance_factor - 250.).abs() < 1e-3);
    }

    #[test]
    fn noisy_current_gyro_cannot_create_rear_distance_excitation() {
        let mut array = [0.; 23];
        array[0] = 6_378_137.;
        array[6] = 1.;
        array[16] = 1.;
        array[22] = 1.5;
        let state = NominalState::from_array(array).unwrap();
        let prior = DenseCovariance(Matrix::from_diagonal([1e-10; 21]));
        let white = Matrix::from_diagonal([0.01, 0.01, 0.01, 0.000316, 0.000316, 0.000316]);
        let dt = 0.01;
        let earth = state.q_es.inverse() * EARTH_RATE;
        let mut straight = GyroWindow::default();
        let mut turning = GyroWindow::default();
        for _ in 0..10 {
            straight.record(input(earth.into_array()), dt, false, dt, false);
            turning.record(
                input((earth + Vector3::new(0., 0., 0.2)).into_array()),
                dt,
                false,
                dt,
                false,
            );
        }
        for measured in [[0., 0.3, -0.4], [0., -0.5, 1.]] {
            let prediction = Prediction::new(&state, input(measured), dt).unwrap();
            assert_eq!(
                GyroWindow::distance_sensitivity_for_rate(
                    straight.predict(dt),
                    &prediction,
                    &prior,
                    &white,
                ),
                [0.; 2]
            );
            let excited = GyroWindow::distance_sensitivity_for_rate(
                turning.predict(dt),
                &prediction,
                &prior,
                &white,
            );
            assert!((excited[0] + 0.2 * dt).abs() < 1e-6);
            assert_eq!(excited[1], 0.);
        }
    }
}
