//! Host-only joint navigation, endpoint angular-rate and angular-acceleration EKF.
//!
//! The persistent raw rate is `u = omega - b_omega`, with constant uncertain
//! correction `b_omega`. Component acceleration obeys `du = alpha dt` and
//! `d alpha = sqrt(q_j) dW` in sensor axes. The gyro observes the integral of u
//! over one physical aperture, divided by its duration, with white noise Qg/T.
//! Exact common jerk factors relate each segment's mean, endpoint and alpha.
//! A single accelerometer aperture-error variable drives every substep.
//!
//! Navigation uses the production Prediction with each segment's mean rate.
//! Segments split at the receiver epoch and at fixed integration boundaries.
//! A receiver-time clone retains its covariance and cross with the endpoint.
//! Both observations are linearized about the forecast window: gyro first,
//! then the receiver residual adjusted by the clone's gyro correction. One
//! endpoint injection/reset follows the complete update. In particular, clock
//! changes do not silently reinterpret an old clone as a new acquisition time.
//!
//! Exactness applies to linear Gaussian motion functionals, not to nonlinear
//! navigation, rotations, uncertain-clock association, or rate/lever products.
//! Constant bias, independent accel/gyro noise and no vehicle pseudo rows are
//! explicit restrictions. This reference makes no embedded cost claim.

use anyhow::{Result, anyhow, bail, ensure};
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::estimation::{
    BlockDiagnostic, InnovationDiagnostic, MeasurementKind, UpdateDiagnostics,
};
use sensor_fusion::navigation::measurement;
use sensor_fusion::navigation::prediction::{ImuInput, Prediction};
use sensor_fusion::navigation::state::{ErrorMatrix, ErrorState, reset_jacobian};
use sensor_fusion::navigation::{
    FilterConfig, GnssObservation, ImuInterval, NavigationSnapshot, NominalState, Observations,
    Phase, StepReport, VelocityProjection,
};
use stack_algebra::robotics::Vector3;

const NAV: usize = 21;
const JOINT: usize = 27;
const WINDOW: usize = 33;
const RATE: usize = 21;
const ALPHA: usize = 24;
const INTEGRAL: usize = 27;
const ACCEL_ERROR: usize = 30;
const BIAS: usize = 12;
const CLOCK: usize = 18;
const ROWS: usize = 6;
pub const INITIAL_PHYSICAL_RATE_SIGMA_RAD_S: f64 = 1.0;
pub const INITIAL_ACCELERATION_SIGMA_RAD_S2: f64 = 1.0;
type Covariance = [[f64; JOINT]; JOINT];
type WindowCovariance = [[f64; WINDOW]; WINDOW];
type Innovation = [[f64; ROWS]; ROWS];

/// Instantaneous endpoint inertial rate in sensor axes and its component
/// derivative. Covariance order is [physical rate xyz, acceleration xyz].
#[derive(Clone, Debug)]
pub struct MotionSnapshot {
    pub epoch_s: f64,
    pub rate_rad_s: [f64; 3],
    pub acceleration_rad_s2: [f64; 3],
    /// Unrounded host marginal for reconstructing the full joint diagnostic.
    pub navigation_covariance: [[f64; NAV]; NAV],
    pub covariance: [[f64; 6]; 6],
    pub navigation_cross_covariance: [[f64; 6]; NAV],
}

/// Pre-update gyro-average innovation. `nis` is the three-dimensional
/// quadratic form, not its value divided by three; lower*lower^T is S.
#[derive(Clone, Debug)]
pub struct GyroDiagnostic {
    pub epoch_s: f64,
    pub residual: [f64; 3],
    pub lower: [[f64; 3]; 3],
    pub nis: f64,
}

#[derive(Clone, Copy, Debug)]
struct MotionMean {
    navigation: NominalState,
    raw_rate: [f64; 3],
    alpha: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct RateAccelerationFilter {
    config: FilterConfig,
    mean: MotionMean,
    covariance: Covariance,
    epoch_s: f64,
    jerk_density: f64,
    integration_substeps: usize,
    last_gnss_stamp_s: Option<f64>,
    gyro_diagnostic: Option<GyroDiagnostic>,
}

impl RateAccelerationFilter {
    /// Corrected physical rate and alpha have independent N(0,I) priors,
    /// independent of navigation. In raw coordinates P_xu=-P_xb and
    /// P_uu=I+P_bb. No first sample or truth value initializes either mean.
    pub fn new(
        config: FilterConfig,
        nominal: NominalState,
        prior: Udu<NAV>,
        epoch_s: f64,
        jerk_density: f64,
        integration_substeps: usize,
    ) -> Result<Self> {
        config
            .validate()
            .map_err(|e| anyhow!("rate/acceleration configuration: {e:?}"))?;
        nominal
            .validate()
            .map_err(|e| anyhow!("rate/acceleration nominal: {e:?}"))?;
        ensure!(epoch_s.is_finite(), "rate/acceleration epoch is not finite");
        ensure!(
            jerk_density.is_finite() && jerk_density >= 0.0,
            "angular-jerk density must be finite and nonnegative"
        );
        ensure!(
            integration_substeps > 0,
            "integration substeps must be positive"
        );
        ensure!(
            config
                .noise
                .bias_clock
                .intensity()
                .iter()
                .all(|&v| v == 0.0),
            "rate/acceleration reference does not implement bias/clock diffusion"
        );
        let imu = config.noise.imu.intensity();
        for i in 0..3 {
            for j in 3..6 {
                ensure!(
                    imu[(i, j)] == 0.0 && imu[(j, i)] == 0.0,
                    "rate/acceleration reference requires independent accel/gyro white noise"
                );
            }
        }
        let navigation = prior.to_covariance();
        let mut covariance = [[0.0; JOINT]; JOINT];
        for i in 0..NAV {
            for j in 0..NAV {
                covariance[i][j] = f64::from(navigation[(i, j)]);
            }
            for axis in 0..3 {
                let cross = -f64::from(navigation[(i, BIAS + axis)]);
                covariance[i][RATE + axis] = cross;
                covariance[RATE + axis][i] = cross;
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                covariance[RATE + i][RATE + j] = f64::from(navigation[(BIAS + i, BIAS + j)])
                    + if i == j {
                        INITIAL_PHYSICAL_RATE_SIGMA_RAD_S.powi(2)
                    } else {
                        0.0
                    };
            }
            covariance[ALPHA + i][ALPHA + i] = INITIAL_ACCELERATION_SIGMA_RAD_S2.powi(2);
        }
        validate_covariance(&covariance)?;
        Ok(Self {
            config,
            mean: MotionMean {
                navigation: nominal,
                raw_rate: std::array::from_fn(|i| -f64::from(nominal.b_omega[i])),
                alpha: [0.0; 3],
            },
            covariance,
            epoch_s,
            jerk_density,
            integration_substeps,
            last_gnss_stamp_s: None,
            gyro_diagnostic: None,
        })
    }

    /// Transactional whole-aperture update. `correction` is the TOTAL window
    /// injection (gyro and accepted receiver rows), in the forecast tangent.
    pub fn step(
        &mut self,
        interval: ImuInterval,
        observations: Observations,
    ) -> Result<StepReport> {
        ensure!(
            interval.start_s.is_finite()
                && interval.end_s.is_finite()
                && interval.end_s > interval.start_s
                && interval.start_s == self.epoch_s,
            "rate/acceleration interval is invalid or noncontiguous"
        );
        ensure!(
            interval.input.is_finite(),
            "rate/acceleration IMU sample is not finite"
        );
        let dt = interval.end_s - interval.start_s;
        ensure!(
            dt <= f64::from(self.config.max_interval_s),
            "rate/acceleration interval exceeds configured maximum"
        );
        ensure!(
            !observations.constraints.rear_axle && !observations.constraints.gyro_turn,
            "rate/acceleration reference does not implement vehicle pseudo observations"
        );
        if let Some(g) = observations.gnss {
            ensure!(
                g.stamp_s.is_finite()
                    && g.position_e.is_finite()
                    && (g.velocity_projection.dimensions() == 0 || g.velocity_e.is_finite()),
                "rate/acceleration receiver observation is not finite"
            );
            ensure!(
                self.last_gnss_stamp_s.is_none_or(|last| g.stamp_s > last),
                "rate/acceleration receiver observation was already consumed"
            );
        }
        let intensity = self.config.noise.imu.intensity();
        let accel_noise =
            std::array::from_fn(|i| std::array::from_fn(|j| f64::from(intensity[(i, j)]) / dt));
        let gyro_noise = std::array::from_fn(|i| {
            std::array::from_fn(|j| f64::from(intensity[(i + 3, j + 3)]) / dt)
        });
        let requested_offset = observations
            .gnss
            .map(|g| g.stamp_s - f64::from(self.mean.navigation.delay_s) - interval.start_s);
        let receiver_offset = requested_offset.filter(|t| (0.0..=dt).contains(t));
        let mut timing_rejected = requested_offset.is_some() && receiver_offset.is_none();
        let mut window = self.forecast_window(interval.input, dt, &accel_noise, receiver_offset)?;
        let gyro = window.condition_gyro(interval.input, dt, &gyro_noise, &self.config)?;
        let mut total_delta = gyro.endpoint;
        let mut diagnostics = UpdateDiagnostics::default();
        if let (Some(gnss), Some(offset), Some(clone)) =
            (observations.gnss, receiver_offset, window.receiver.as_ref())
        {
            if (0.0..=dt).contains(&(offset - total_delta[CLOCK])) {
                // The clone mean and H remain at the ORIGINAL forecast epoch.
                // Clock sensitivity inside H accounts for the gyro-induced
                // acquisition-time change without an inconsistent relinearization.
                let mut observation =
                    receiver_model(&clone.mean, interval.input, dt, gnss, &self.config)?;
                for row in 0..observation.rows {
                    observation.residual[row] -= dot(&observation.map[row], &gyro.receiver);
                }
                let cross = multiply(&clone.cross, &transpose(&observation.map));
                let mut innovation = multiply(
                    &multiply(&observation.map, &clone.covariance),
                    &transpose(&observation.map),
                );
                add(&mut innovation, &observation.covariance);
                let accepted = gate_receiver(&observation, &innovation, &self.config)?;
                diagnostics = accepted.diagnostics;
                if accepted.rows != 0 {
                    let (cross, innovation, residual) = select_rows(
                        &cross,
                        &innovation,
                        &observation.residual,
                        &accepted.indices,
                        accepted.rows,
                    );
                    let update = condition(
                        &window.covariance,
                        &cross,
                        &innovation,
                        &residual,
                        accepted.rows,
                        &considered::<WINDOW>(&self.config),
                    )?;
                    if (0.0..=dt).contains(&(offset - total_delta[CLOCK] - update.delta[CLOCK])) {
                        window.covariance = update.covariance;
                        for (delta, change) in total_delta.iter_mut().zip(update.delta) {
                            *delta += change;
                        }
                    } else {
                        // Fixed-prior retry drops only GNSS; retain the complete
                        // gyro-conditioned endpoint and its process correlations.
                        timing_rejected = true;
                        diagnostics = UpdateDiagnostics::default();
                    }
                }
            } else {
                timing_rejected = true;
            }
        }
        let mut next = self.clone();
        next.mean = window.mean;
        next.covariance = std::array::from_fn(|i| std::array::from_fn(|j| window.covariance[i][j]));
        let correction = std::array::from_fn(|i| total_delta[i]);
        next.inject_and_reset(&correction)?;
        next.epoch_s = interval.end_s;
        next.gyro_diagnostic = Some(GyroDiagnostic {
            epoch_s: interval.end_s,
            ..gyro.diagnostic
        });
        if let Some(gnss) = observations.gnss {
            next.last_gnss_stamp_s = Some(gnss.stamp_s);
        }
        *self = next;
        Ok(StepReport {
            epoch_s: interval.end_s,
            diagnostics,
            timing_rejected,
            correction: ErrorState::from_fn(|i, _| correction[i] as f32),
        })
    }

    pub fn snapshot(&self) -> Result<NavigationSnapshot> {
        validate_covariance(&self.covariance)?;
        let covariance = ErrorMatrix::from_fn(|i, j| self.covariance[i][j] as f32);
        ensure!(
            covariance.iter().all(|v| v.is_finite()),
            "navigation covariance overflows f32"
        );
        Ok(NavigationSnapshot {
            epoch_s: self.epoch_s,
            state: self.mean.navigation,
            covariance,
            phase: Phase::Navigation,
        })
    }

    pub fn motion_snapshot(&self) -> MotionSnapshot {
        let sources = |component: usize| {
            if component < 3 {
                (RATE + component, Some(BIAS + component))
            } else {
                (ALPHA + component - 3, None)
            }
        };
        MotionSnapshot {
            epoch_s: self.epoch_s,
            rate_rad_s: std::array::from_fn(|i| {
                self.mean.raw_rate[i] + f64::from(self.mean.navigation.b_omega[i])
            }),
            acceleration_rad_s2: self.mean.alpha,
            navigation_covariance: std::array::from_fn(|i| {
                std::array::from_fn(|j| self.covariance[i][j])
            }),
            covariance: std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let (a, b) = sources(i);
                    let (c, d) = sources(j);
                    self.covariance[a][c]
                        + b.map_or(0.0, |b| self.covariance[b][c])
                        + d.map_or(0.0, |d| self.covariance[a][d])
                        + b.zip(d).map_or(0.0, |(b, d)| self.covariance[b][d])
                })
            }),
            navigation_cross_covariance: std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let (a, b) = sources(j);
                    self.covariance[i][a] + b.map_or(0.0, |b| self.covariance[i][b])
                })
            }),
        }
    }

    pub fn gyro_diagnostic(&self) -> Option<&GyroDiagnostic> {
        self.gyro_diagnostic.as_ref()
    }

    /// Full27 diagnostic with true-minus-estimate endpoint errors. Raw-rate
    /// error is physical-rate error minus gyro-correction error. A scaled
    /// Cholesky certifies positive definiteness at this checkpoint without
    /// jitter; chi-square interpretation needs a matched joint population.
    pub fn motion_joint_nees(
        &self,
        nav_error: &[f64; NAV],
        rate_error: &[f64; 3],
        alpha_error: &[f64; 3],
    ) -> Result<f64> {
        let error = std::array::from_fn(|i| {
            if i < NAV {
                nav_error[i]
            } else if i < ALPHA {
                rate_error[i - RATE] - nav_error[BIAS + i - RATE]
            } else {
                alpha_error[i - ALPHA]
            }
        });
        full_nees(&self.covariance, &error)
    }

    fn inject_and_reset(&mut self, delta: &[f64; JOINT]) -> Result<()> {
        let navigation = ErrorState::from_fn(|i, _| delta[i] as f32);
        self.mean.navigation = self
            .mean
            .navigation
            .inject(&navigation)
            .map_err(|e| anyhow!("rate/acceleration core injection: {e:?}"))?;
        for axis in 0..3 {
            self.mean.raw_rate[axis] += delta[RATE + axis];
            self.mean.alpha[axis] += delta[ALPHA + axis];
        }
        let reset = reset_jacobian(&navigation);
        // diag(J21,I6), including EVERY navigation/motion cross covariance.
        for base in [6, 15] {
            if navigation.iter().skip(base).take(3).all(|&v| v == 0.0) {
                continue;
            }
            for column in 0..JOINT {
                let before: [f64; 3] = std::array::from_fn(|i| self.covariance[base + i][column]);
                for i in 0..3 {
                    self.covariance[base + i][column] = (0..3)
                        .map(|j| f64::from(reset[(base + i, base + j)]) * before[j])
                        .sum();
                }
            }
            for row in &mut self.covariance {
                let before: [f64; 3] = std::array::from_fn(|i| row[base + i]);
                for i in 0..3 {
                    row[base + i] = (0..3)
                        .map(|j| f64::from(reset[(base + i, base + j)]) * before[j])
                        .sum();
                }
            }
        }
        ensure!(
            self.mean
                .raw_rate
                .iter()
                .chain(&self.mean.alpha)
                .all(|v| v.is_finite()),
            "rate/acceleration motion is not finite"
        );
        validate_covariance(&self.covariance)
    }

    fn forecast_window(
        &self,
        input: ImuInput,
        dt: f64,
        accel_noise: &[[f64; 3]; 3],
        receiver_offset: Option<f64>,
    ) -> Result<WindowState> {
        let mut window = WindowState::new(self, accel_noise);
        let mut current = 0.0;
        if receiver_offset == Some(0.0) {
            window.retain_receiver();
        }
        for index in 1..=self.integration_substeps {
            let boundary = if index == self.integration_substeps {
                dt
            } else {
                dt * index as f64 / self.integration_substeps as f64
            };
            if let Some(offset) = receiver_offset.filter(|&t| t > current && t < boundary) {
                window.advance(input, offset - current, self.jerk_density)?;
                current = offset;
                window.retain_receiver();
            }
            if boundary > current {
                window.advance(input, boundary - current, self.jerk_density)?;
            }
            current = boundary;
            if receiver_offset == Some(boundary) {
                window.retain_receiver();
            }
        }
        ensure!(
            receiver_offset.is_none() || window.receiver.is_some(),
            "receiver clone was not retained"
        );
        Ok(window)
    }
}

#[derive(Clone)]
struct ReceiverClone {
    mean: MotionMean,
    covariance: Covariance,
    cross: [[f64; JOINT]; WINDOW],
}

struct WindowState {
    mean: MotionMean,
    integral: [f64; 3],
    covariance: WindowCovariance,
    receiver: Option<ReceiverClone>,
}

struct GyroUpdate {
    endpoint: [f64; WINDOW],
    receiver: [f64; JOINT],
    diagnostic: GyroDiagnostic,
}

impl WindowState {
    fn new(filter: &RateAccelerationFilter, accel_noise: &[[f64; 3]; 3]) -> Self {
        let mut covariance = [[0.0; WINDOW]; WINDOW];
        for (i, row) in covariance.iter_mut().enumerate().take(JOINT) {
            row[..JOINT].copy_from_slice(&filter.covariance[i]);
        }
        for i in 0..3 {
            for j in 0..3 {
                covariance[ACCEL_ERROR + i][ACCEL_ERROR + j] = accel_noise[i][j];
            }
        }
        Self {
            mean: filter.mean,
            integral: [0.0; 3],
            covariance,
            receiver: None,
        }
    }

    fn retain_receiver(&mut self) {
        self.receiver = Some(ReceiverClone {
            mean: self.mean,
            covariance: std::array::from_fn(|i| std::array::from_fn(|j| self.covariance[i][j])),
            cross: std::array::from_fn(|i| std::array::from_fn(|j| self.covariance[i][j])),
        });
    }

    fn advance(&mut self, measured: ImuInput, dt: f64, jerk_density: f64) -> Result<()> {
        ensure!(dt.is_finite() && dt > 0.0, "invalid integration segment");
        let input = ImuInput {
            specific_force: measured.specific_force,
            angular_rate: Vector3::from_array(std::array::from_fn(|i| {
                (self.mean.raw_rate[i] + 0.5 * dt * self.mean.alpha[i]) as f32
            })),
        };
        let prediction = Prediction::new(&self.mean.navigation, input, dt as f32)
            .map_err(|e| anyhow!("rate/acceleration core prediction: {e:?}"))?;
        let (transition, process) = segment_maps(&prediction, dt, jerk_density);
        self.covariance = propagate_covariance(&transition, &self.covariance, &process);
        if let Some(clone) = &mut self.receiver {
            clone.cross = multiply(&transition, &clone.cross);
        }
        for axis in 0..3 {
            self.integral[axis] +=
                dt * (self.mean.raw_rate[axis] + 0.5 * dt * self.mean.alpha[axis]);
            self.mean.raw_rate[axis] += dt * self.mean.alpha[axis];
        }
        self.mean.navigation = prediction.end;
        validate_covariance(&self.covariance)
    }

    fn condition_gyro(
        &mut self,
        input: ImuInput,
        dt: f64,
        noise: &[[f64; 3]; 3],
        config: &FilterConfig,
    ) -> Result<GyroUpdate> {
        let residual: [f64; 3] =
            std::array::from_fn(|i| f64::from(input.angular_rate[i]) - self.integral[i] / dt);
        let innovation: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                self.covariance[INTEGRAL + i][INTEGRAL + j] / dt / dt + noise[i][j]
            })
        });
        let cross: [[f64; 3]; WINDOW] =
            std::array::from_fn(|i| std::array::from_fn(|j| self.covariance[i][INTEGRAL + j] / dt));
        let mask = considered::<WINDOW>(config);
        let endpoint = condition(&self.covariance, &cross, &innovation, &residual, 3, &mask)?;
        let mut receiver_delta = [0.0; JOINT];
        if let Some(clone) = &mut self.receiver {
            let receiver_cross: [[f64; 3]; JOINT] =
                std::array::from_fn(|i| std::array::from_fn(|j| clone.cross[INTEGRAL + j][i] / dt));
            let receiver_mask = considered::<JOINT>(config);
            let receiver = condition(
                &clone.covariance,
                &receiver_cross,
                &innovation,
                &residual,
                3,
                &receiver_mask,
            )?;
            // General Joseph cross update for either estimated or considered
            // coordinates at each end. Clone and endpoint are NOT independent.
            for (i, row) in clone.cross.iter_mut().enumerate() {
                for (j, value) in row.iter_mut().enumerate() {
                    if !mask[i] || !receiver_mask[j] {
                        *value -= dot(&endpoint.weighted[i], &receiver.weighted[j]);
                    }
                }
            }
            clone.covariance = receiver.covariance;
            receiver_delta = receiver.delta;
        }
        self.covariance = endpoint.covariance;
        let lower = cholesky(&innovation, 3)?;
        let whitened = solve_lower(&lower, &residual, 3);
        let nis = dot(&whitened, &whitened);
        ensure!(nis.is_finite(), "gyro innovation score is not finite");
        Ok(GyroUpdate {
            endpoint: endpoint.delta,
            receiver: receiver_delta,
            diagnostic: GyroDiagnostic {
                epoch_s: 0.0,
                residual,
                lower,
                nis,
            },
        })
    }
}

/// Three exact independent Brownian factors per sensor axis. Their rate,
/// acceleration and segment-mean coefficients have the SAME source columns.
fn segment_maps(
    prediction: &Prediction,
    dt: f64,
    density: f64,
) -> (WindowCovariance, [[f64; 9]; WINDOW]) {
    let phi = prediction.transition();
    let input = prediction.input_jacobian();
    let mut transition = identity::<WINDOW>();
    for i in 0..NAV {
        for j in 0..NAV {
            transition[i][j] = f64::from(phi[(i, j)]);
        }
        for axis in 0..3 {
            let rate = f64::from(input[(i, axis + 3)]);
            transition[i][RATE + axis] = rate;
            transition[i][ALPHA + axis] = 0.5 * dt * rate;
            transition[i][ACCEL_ERROR + axis] = f64::from(input[(i, axis)]);
        }
    }
    let sigma_alpha = (density * dt).sqrt();
    let sigma_rate = sigma_alpha * dt;
    let end_factor = [sigma_rate * 0.5, sigma_rate / 12.0_f64.sqrt(), 0.0];
    let alpha_factor = [sigma_alpha, 0.0, 0.0];
    let mean_factor = [
        sigma_rate / 6.0,
        sigma_rate / 48.0_f64.sqrt(),
        sigma_rate / 720.0_f64.sqrt(),
    ];
    let mut process = [[0.0; 9]; WINDOW];
    for axis in 0..3 {
        transition[RATE + axis][ALPHA + axis] = dt;
        transition[INTEGRAL + axis][RATE + axis] = dt;
        transition[INTEGRAL + axis][ALPHA + axis] = 0.5 * dt * dt;
        for source in 0..3 {
            let column = 3 * axis + source;
            process[RATE + axis][column] = end_factor[source];
            process[ALPHA + axis][column] = alpha_factor[source];
            process[INTEGRAL + axis][column] = dt * mean_factor[source];
            for i in 0..NAV {
                process[i][column] = f64::from(input[(i, axis + 3)]) * mean_factor[source];
            }
        }
    }
    (transition, process)
}

struct ReceiverModel {
    rows: usize,
    map: [[f64; JOINT]; ROWS],
    covariance: Innovation,
    residual: [f64; ROWS],
}

fn receiver_model(
    mean: &MotionMean,
    measured: ImuInput,
    dt: f64,
    gnss: GnssObservation,
    config: &FilterConfig,
) -> Result<ReceiverModel> {
    let input = ImuInput {
        specific_force: measured.specific_force,
        angular_rate: Vector3::from_array(mean.raw_rate.map(|v| v as f32)),
    };
    let native = measurement::gnss(&mean.navigation, input, &config.geometry);
    // dense(0).time_derivative is the production continuous nominal derivative
    // at THIS acquisition state and instantaneous rate; it is independent of
    // the positive duration used to construct the derivative provider.
    let derivative = Prediction::new(&mean.navigation, input, dt as f32)
        .and_then(|p| p.dense(0.0))
        .map_err(|e| anyhow!("rate/acceleration receiver time derivative: {e:?}"))?
        .time_derivative;
    let mut local = [[0.0; JOINT]; ROWS];
    for (row, coefficients) in local.iter_mut().enumerate() {
        for (col, value) in coefficients.iter_mut().enumerate().take(NAV) {
            *value = f64::from(native.h[(row, col)]);
        }
        for axis in 0..3 {
            coefficients[RATE + axis] = f64::from(native.d[(row, axis + 3)]);
        }
        let nav_time: f64 = (0..NAV)
            .map(|i| f64::from(native.h[(row, i)]) * f64::from(derivative[i]))
            .sum();
        let rate_time: f64 = (0..3).map(|i| coefficients[RATE + i] * mean.alpha[i]).sum();
        coefficients[CLOCK] -= nav_time + rate_time;
    }
    let projection: [[f64; 3]; 3] = match gnss.velocity_projection {
        VelocityProjection::Ecef => identity(),
        VelocityProjection::HorizontalNed(rotation) => {
            let matrix = rotation.matrix();
            std::array::from_fn(|i| std::array::from_fn(|j| f64::from(matrix[(i, j)])))
        }
        VelocityProjection::Unavailable => [[0.0; 3]; 3],
    };
    // GnssObservation already supplies R in its declared measurement basis.
    let noise = gnss.covariance.covariance();
    let mut result = ReceiverModel {
        rows: 3 + gnss.velocity_projection.dimensions(),
        map: [[0.0; JOINT]; ROWS],
        covariance: std::array::from_fn(|i| std::array::from_fn(|j| f64::from(noise[(i, j)]))),
        residual: [0.0; ROWS],
    };
    for row in 0..result.rows {
        for (source, coefficients) in local.iter().enumerate() {
            let weight = if row < 3 {
                if source == row { 1.0 } else { 0.0 }
            } else if source >= 3 {
                projection[row - 3][source - 3]
            } else {
                0.0
            };
            if weight == 0.0 {
                continue;
            }
            let observed = if source < 3 {
                gnss.position_e[source]
            } else {
                f64::from(gnss.velocity_e[source - 3])
            };
            result.residual[row] += weight * (observed - native.value[source]);
            for (value, coefficient) in result.map[row].iter_mut().zip(coefficients) {
                *value += weight * coefficient;
            }
        }
    }
    Ok(result)
}

struct AcceptedRows {
    indices: [usize; ROWS],
    rows: usize,
    diagnostics: UpdateDiagnostics,
}

fn gate_receiver(
    model: &ReceiverModel,
    innovation: &Innovation,
    config: &FilterConfig,
) -> Result<AcceptedRows> {
    let mut result = AcceptedRows {
        indices: [0; ROWS],
        rows: 0,
        diagnostics: UpdateDiagnostics::default(),
    };
    for (kind, first, rows, limit) in [
        (
            MeasurementKind::GnssPosition,
            0,
            3,
            config.gates.gnss_position,
        ),
        (
            MeasurementKind::GnssVelocity,
            3,
            model.rows - 3,
            if model.rows == 5 {
                config.gates.gnss_horizontal_velocity
            } else {
                config.gates.gnss_velocity
            },
        ),
    ] {
        if rows == 0 {
            continue;
        }
        let marginal: Innovation = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i < rows && j < rows {
                    innovation[first + i][first + j]
                } else {
                    0.0
                }
            })
        });
        let residual = std::array::from_fn(|i| {
            if i < rows {
                model.residual[first + i]
            } else {
                0.0
            }
        });
        let lower = cholesky(&marginal, rows)?;
        let whitened = solve_lower(&lower, &residual, rows);
        let nis = dot(&whitened, &whitened);
        ensure!(
            nis.is_finite(),
            "rate/acceleration receiver NIS is not finite"
        );
        let accepted = nis <= f64::from(limit);
        result.diagnostics.blocks[kind.index()] = BlockDiagnostic {
            present: true,
            accepted,
            dimension: rows as u8,
            normalized_innovation_squared: nis as f32,
            innovation: Some(InnovationDiagnostic {
                residual: std::array::from_fn(|i| if i < rows { residual[i] as f32 } else { 0.0 }),
                lower: std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        if i < rows && j <= i {
                            lower[i][j] as f32
                        } else {
                            0.0
                        }
                    })
                }),
            }),
        };
        if accepted {
            result.diagnostics.accepted_rows += rows as u8;
            for row in first..first + rows {
                result.indices[result.rows] = row;
                result.rows += 1;
            }
        }
    }
    Ok(result)
}

fn considered<const N: usize>(config: &FilterConfig) -> [bool; N] {
    let mut result = [false; N];
    result[9..12].fill(!config.calibration.accelerometer_correction);
    result[12..15].fill(!config.calibration.gyro_correction);
    result[15..18].fill(!config.calibration.mounting);
    result[18] = !config.calibration.time_offset;
    result[19] = !config.calibration.antenna_height;
    result[20] = !config.calibration.rear_axle_distance;
    result
}

struct Conditioned<const N: usize, const M: usize> {
    covariance: [[f64; N]; N],
    delta: [f64; N],
    weighted: [[f64; M]; N],
}

/// Joseph covariance for optimal gains on estimated rows and zero gains on
/// considered rows. Cross-covariance reduction remains when just one is held.
fn condition<const N: usize, const M: usize>(
    prior: &[[f64; N]; N],
    cross: &[[f64; M]; N],
    innovation: &[[f64; M]; M],
    residual: &[f64; M],
    rows: usize,
    considered: &[bool; N],
) -> Result<Conditioned<N, M>> {
    let lower = cholesky(innovation, rows)?;
    let whitened = solve_lower(&lower, residual, rows);
    let weighted: [[f64; M]; N] = std::array::from_fn(|i| solve_lower(&lower, &cross[i], rows));
    let delta = std::array::from_fn(|i| {
        if considered[i] {
            0.0
        } else {
            dot(&weighted[i], &whitened)
        }
    });
    let mut covariance = *prior;
    for i in 0..N {
        for j in 0..=i {
            if !considered[i] || !considered[j] {
                covariance[i][j] -= dot(&weighted[i], &weighted[j]);
                covariance[j][i] = covariance[i][j];
            }
        }
    }
    ensure!(
        delta.iter().all(|v: &f64| v.is_finite()),
        "motion-window correction is not finite"
    );
    validate_covariance(&covariance)?;
    Ok(Conditioned {
        covariance,
        delta,
        weighted,
    })
}

fn select_rows<const N: usize>(
    cross: &[[f64; ROWS]; N],
    innovation: &Innovation,
    residual: &[f64; ROWS],
    indices: &[usize; ROWS],
    rows: usize,
) -> ([[f64; ROWS]; N], Innovation, [f64; ROWS]) {
    (
        std::array::from_fn(|i| {
            std::array::from_fn(|j| if j < rows { cross[i][indices[j]] } else { 0.0 })
        }),
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i < rows && j < rows {
                    innovation[indices[i]][indices[j]]
                } else {
                    0.0
                }
            })
        }),
        std::array::from_fn(|i| if i < rows { residual[indices[i]] } else { 0.0 }),
    )
}

fn full_nees<const N: usize>(covariance: &[[f64; N]; N], error: &[f64; N]) -> Result<f64> {
    ensure!(
        error.iter().all(|v| v.is_finite()),
        "motion-window scoring error is not finite"
    );
    let mut scale = [0.0; N];
    for (i, value) in scale.iter_mut().enumerate() {
        ensure!(
            covariance[i][i].is_finite() && covariance[i][i] > 0.0,
            "full joint covariance has a nonpositive diagonal at {i}"
        );
        *value = covariance[i][i].sqrt();
    }
    let scaled: [[f64; N]; N] =
        std::array::from_fn(|i| std::array::from_fn(|j| covariance[i][j] / scale[i] / scale[j]));
    let lower = cholesky(&scaled, N)?;
    let scaled_error = std::array::from_fn(|i| error[i] / scale[i]);
    let whitened = solve_lower(&lower, &scaled_error, N);
    let score = dot(&whitened, &whitened);
    ensure!(score.is_finite(), "full joint NEES is not finite");
    Ok(score)
}

fn cholesky<const N: usize>(covariance: &[[f64; N]; N], rows: usize) -> Result<[[f64; N]; N]> {
    ensure!(rows > 0 && rows <= N, "invalid observation dimension");
    let mut lower = [[0.0; N]; N];
    for i in 0..rows {
        for j in 0..=i {
            let mut value = covariance[i][j];
            for k in 0..j {
                value -= lower[i][k] * lower[j][k];
            }
            ensure!(value.is_finite(), "nonfinite covariance factor");
            if i == j {
                ensure!(value > 0.0, "covariance is not positive definite at {i}");
                lower[i][j] = value.sqrt();
            } else {
                lower[i][j] = value / lower[j][j];
            }
        }
    }
    Ok(lower)
}

fn solve_lower<const N: usize>(lower: &[[f64; N]; N], value: &[f64; N], rows: usize) -> [f64; N] {
    let mut result = [0.0; N];
    for i in 0..rows {
        let mut next = value[i];
        for (j, &component) in result.iter().enumerate().take(i) {
            next -= lower[i][j] * component;
        }
        result[i] = next / lower[i][i];
    }
    result
}

fn validate_covariance<const N: usize>(covariance: &[[f64; N]; N]) -> Result<()> {
    for (i, row) in covariance.iter().enumerate() {
        if row[i] < 0.0 || row.iter().any(|v| !v.is_finite()) {
            bail!("motion-window covariance has a negative variance or nonfinite entry at {i}");
        }
    }
    Ok(())
}

fn identity<const N: usize>() -> [[f64; N]; N] {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))
}

fn transpose<const R: usize, const C: usize>(a: &[[f64; C]; R]) -> [[f64; R]; C] {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

fn multiply<const R: usize, const K: usize, const C: usize>(
    a: &[[f64; K]; R],
    b: &[[f64; C]; K],
) -> [[f64; C]; R] {
    let mut result = [[0.0; C]; R];
    for i in 0..R {
        for (k, row) in b.iter().enumerate() {
            let coefficient = a[i][k];
            if coefficient == 0.0 {
                continue;
            }
            for (destination, &value) in result[i].iter_mut().zip(row) {
                *destination += coefficient * value;
            }
        }
    }
    result
}

fn propagate_covariance<const N: usize, const C: usize>(
    transition: &[[f64; N]; N],
    prior: &[[f64; N]; N],
    process: &[[f64; C]; N],
) -> [[f64; N]; N] {
    let mapped = multiply(transition, prior);
    let mut result = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..=i {
            let value = dot(&mapped[i], &transition[j]) + dot(&process[i], &process[j]);
            result[i][j] = value;
            result[j][i] = value;
        }
    }
    result
}

fn dot<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn add<const R: usize, const C: usize>(a: &mut [[f64; C]; R], b: &[[f64; C]; R]) {
    for (row, addition) in a.iter_mut().zip(b) {
        for (value, addition) in row.iter_mut().zip(addition) {
            *value += addition;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sensor_fusion::navigation::geodetic::Position;
    use sensor_fusion::navigation::{
        CalibrationPolicy, ConstraintValidity, MeasurementCovariance, SpectralDensity,
    };
    use stack_algebra::{Matrix, Vector};

    fn fixture() -> (FilterConfig, NominalState, Udu<NAV>) {
        let mut config = sensor_fusion::Config::default().filter;
        config.noise.bias_clock = SpectralDensity::diagonal(Vector::zeros()).unwrap();
        config.calibration = CalibrationPolicy::estimate_all();
        config.max_interval_s = 0.1;
        config.geometry.antenna_fixed_car = Vector3::new(0.7, 0.2, 0.0);
        config.gates.gnss_position = 1e12;
        config.gates.gnss_velocity = 1e12;
        let mut values = [0.0; 23];
        values[0] = 6_378_137.0;
        values[6] = 1.0;
        values[16] = 1.0;
        values[13..16].copy_from_slice(&[0.0002, -0.0001, 0.0003]);
        values[21] = 1.4;
        values[22] = 1.2;
        let nominal = NominalState::from_array(values).unwrap();
        let covariance = Matrix::from_fn(|i, j| {
            (i as f32 + 1.0) * (j as f32 + 1.0) * 4e-6 + if i == j { 0.01 } else { 0.0 }
        });
        (config, nominal, Udu::from_covariance(&covariance).unwrap())
    }

    fn sample() -> ImuInput {
        ImuInput {
            specific_force: Vector3::new(9.7, 0.2, -0.1),
            angular_rate: Vector3::new(0.13, -0.08, 0.21),
        }
    }

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual:.17e}, expected={expected:.17e}, tolerance={tolerance:.3e}"
        );
    }

    fn matrix_close<const R: usize, const C: usize>(
        actual: &[[f64; C]; R],
        expected: &[[f64; C]; R],
        tolerance: f64,
    ) {
        for i in 0..R {
            for j in 0..C {
                close(actual[i][j], expected[i][j], tolerance);
            }
        }
    }

    // Independent Gauss-Jordan inverse for small positive-definite test
    // innovations. Production uses Cholesky, never this oracle.
    fn inverse<const N: usize>(matrix: &[[f64; N]; N]) -> [[f64; N]; N] {
        let mut left = *matrix;
        let mut right = identity::<N>();
        for pivot in 0..N {
            let best = (pivot..N)
                .max_by(|&a, &b| left[a][pivot].abs().total_cmp(&left[b][pivot].abs()))
                .unwrap();
            left.swap(pivot, best);
            right.swap(pivot, best);
            let divisor = left[pivot][pivot];
            assert!(divisor.is_finite() && divisor != 0.0);
            for j in 0..N {
                left[pivot][j] /= divisor;
                right[pivot][j] /= divisor;
            }
            for i in 0..N {
                if i == pivot {
                    continue;
                }
                let factor = left[i][pivot];
                for j in 0..N {
                    left[i][j] -= factor * left[pivot][j];
                    right[i][j] -= factor * right[pivot][j];
                }
            }
        }
        right
    }

    fn joseph_oracle<const N: usize, const M: usize>(
        prior: &[[f64; N]; N],
        cross: &[[f64; M]; N],
        innovation: &[[f64; M]; M],
        residual: &[f64; M],
        held: &[bool; N],
    ) -> ([[f64; N]; N], [f64; N]) {
        let mut gain = multiply(cross, &inverse(innovation));
        for (row, &held) in gain.iter_mut().zip(held) {
            if held {
                row.fill(0.0);
            }
        }
        let covariance = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let mut value = prior[i][j] - dot(&gain[i], &cross[j]) - dot(&cross[i], &gain[j]);
                for (a, row) in innovation.iter().enumerate() {
                    for (b, &entry) in row.iter().enumerate() {
                        value += gain[i][a] * entry * gain[j][b];
                    }
                }
                value
            })
        });
        (covariance, std::array::from_fn(|i| dot(&gain[i], residual)))
    }

    fn receiver_at(mean: &MotionMean, stamp_s: f64, config: &FilterConfig) -> GnssObservation {
        let native = measurement::gnss(
            &mean.navigation,
            ImuInput {
                specific_force: sample().specific_force,
                angular_rate: Vector3::from_array(mean.raw_rate.map(|v| v as f32)),
            },
            &config.geometry,
        );
        let noise = Matrix::from_fn(|i, j| {
            let a = [0.03, -0.02, 0.015, 0.01, -0.012, 0.008];
            a[i] * a[j]
                + if i == j {
                    if i < 3 { 0.09 } else { 0.0025 }
                } else {
                    0.0
                }
        });
        GnssObservation {
            stamp_s,
            position_e: Position::from_array(std::array::from_fn(|i| native.value[i])),
            velocity_e: Vector3::from_array(std::array::from_fn(|i| native.value[i + 3] as f32)),
            velocity_projection: VelocityProjection::Ecef,
            covariance: MeasurementCovariance::correlated(noise).unwrap(),
        }
    }

    #[test]
    fn initial_motion_prior_is_independent_in_physical_coordinates() {
        let (config, state, prior) = fixture();
        let filter = RateAccelerationFilter::new(config, state, prior, 4.0, 0.01, 2).unwrap();
        let motion = filter.motion_snapshot();
        assert_eq!(motion.epoch_s, 4.0);
        assert_eq!(motion.rate_rad_s, [0.0; 3]);
        assert_eq!(motion.acceleration_rad_s2, [0.0; 3]);
        matrix_close(&motion.covariance, &identity(), 5e-16);
        matrix_close(&motion.navigation_cross_covariance, &[[0.0; 6]; NAV], 0.0);
        assert!(filter.covariance[BIAS][RATE] < 0.0);
        assert!(filter.gyro_diagnostic().is_none());
        let nav_error = [0.01; NAV];
        let rate_error = [0.1, -0.2, 0.3];
        let alpha_error = [-0.15, 0.12, -0.08];
        let nav_covariance =
            std::array::from_fn(|i| std::array::from_fn(|j| filter.covariance[i][j]));
        close(
            filter
                .motion_joint_nees(&nav_error, &rate_error, &alpha_error)
                .unwrap(),
            full_nees(&nav_covariance, &nav_error).unwrap()
                + dot(&rate_error, &rate_error)
                + dot(&alpha_error, &alpha_error),
            1e-14,
        );
    }

    #[test]
    fn exact_jerk_endpoint_mean_and_interior_bridge_survive_segmentation() {
        let (config, state, prior) = fixture();
        let (duration, tau, density) = (0.08_f64, 0.031_f64, 0.7_f64);
        for substeps in [1, 2, 5] {
            let mut filter =
                RateAccelerationFilter::new(config, state, prior, 0.0, density, substeps).unwrap();
            filter.covariance = [[0.0; JOINT]; JOINT];
            filter.mean.raw_rate = [0.13, -0.21, 0.08];
            filter.mean.alpha = [0.4, -0.2, 0.7];
            let window = filter
                .forecast_window(sample(), duration, &[[0.0; 3]; 3], Some(tau))
                .unwrap();
            let clone = window.receiver.as_ref().unwrap();
            let indices = [RATE, ALPHA, INTEGRAL];
            let scales = [1.0, 1.0, 1.0 / duration];
            let expected = [
                [
                    duration.powi(3) / 3.0,
                    duration.powi(2) / 2.0,
                    duration.powi(3) / 8.0,
                ],
                [duration.powi(2) / 2.0, duration, duration.powi(2) / 6.0],
                [
                    duration.powi(3) / 8.0,
                    duration.powi(2) / 6.0,
                    duration.powi(3) / 20.0,
                ],
            ]
            .map(|row| row.map(|v| density * v));
            let actual = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    window.covariance[indices[i]][indices[j]] * scales[i] * scales[j]
                })
            });
            matrix_close(&actual, &expected, 3e-17);
            close(
                clone.covariance[RATE][RATE],
                density * tau.powi(3) / 3.0,
                1e-19,
            );
            close(clone.covariance[ALPHA][ALPHA], density * tau, 1e-17);
            let expected_cross = [
                density * (duration * tau.powi(2) / 2.0 - tau.powi(3) / 6.0),
                density * tau.powi(2) / 2.0,
                density
                    * (duration * tau.powi(2) / 4.0 - tau.powi(3) / 6.0
                        + tau.powi(4) / (24.0 * duration)),
            ];
            let cross: [f64; 3] =
                std::array::from_fn(|i| clone.cross[indices[i]][RATE] * scales[i]);
            for i in 0..3 {
                close(cross[i], expected_cross[i], 3e-19);
            }
            let inverse = inverse(&actual);
            let bridge = clone.covariance[RATE][RATE]
                - (0..3)
                    .map(|i| {
                        (0..3)
                            .map(|j| cross[i] * inverse[i][j] * cross[j])
                            .sum::<f64>()
                    })
                    .sum::<f64>();
            let expected_bridge = density
                * tau.powi(3)
                * (duration - tau).powi(3)
                * (4.0 * duration.powi(2) - 15.0 * duration * tau + 15.0 * tau.powi(2))
                / (12.0 * duration.powi(5));
            assert!(bridge > 0.0);
            close(bridge, expected_bridge, 8e-18);
            for axis in 0..3 {
                close(
                    window.integral[axis],
                    filter.mean.raw_rate[axis] * duration
                        + 0.5 * filter.mean.alpha[axis] * duration.powi(2),
                    1e-17,
                );
                close(
                    window.mean.raw_rate[axis],
                    filter.mean.raw_rate[axis] + filter.mean.alpha[axis] * duration,
                    1e-16,
                );
            }
        }
    }

    #[test]
    fn gyro_window_matches_exact_constant_acceleration_and_white_jerk_conditioning() {
        let (config, state, _) = fixture();
        let mut variances = Vector::<NAV>::from_fn(|_, _| 0.01);
        variances[BIAS] = 0.03;
        let prior = Udu::from_diagonal(variances).unwrap();
        let dt = 0.07_f64;
        let noise = [[0.004, 0.0, 0.0], [0.0, 0.006, 0.0], [0.0, 0.0, 0.005]];
        for density in [0.0, 0.4] {
            for substeps in [1, 4] {
                let mut filter =
                    RateAccelerationFilter::new(config, state, prior, 0.0, density, substeps)
                        .unwrap();
                filter.mean.raw_rate[0] = 0.12;
                filter.mean.alpha[0] = -0.7;
                let mut window = filter
                    .forecast_window(sample(), dt, &[[0.0; 3]; 3], None)
                    .unwrap();
                let pu = filter.covariance[RATE][RATE];
                let pa = filter.covariance[ALPHA][ALPHA];
                let s = pu + dt * dt * pa / 4.0 + density * dt.powi(3) / 20.0 + noise[0][0];
                let cross = [
                    pu + dt * dt * pa / 2.0 + density * dt.powi(3) / 8.0,
                    dt * pa / 2.0 + density * dt * dt / 6.0,
                ];
                let expected_prior = [
                    [
                        pu + dt * dt * pa + density * dt.powi(3) / 3.0,
                        dt * pa + density * dt * dt / 2.0,
                    ],
                    [dt * pa + density * dt * dt / 2.0, pa + density * dt],
                ];
                let residual = f64::from(sample().angular_rate[0])
                    - filter.mean.raw_rate[0]
                    - 0.5 * dt * filter.mean.alpha[0];
                let update = window
                    .condition_gyro(sample(), dt, &noise, &config)
                    .unwrap();
                close(update.diagnostic.lower[0][0].powi(2), s, 1e-14);
                close(update.diagnostic.residual[0], residual, 2e-17);
                for (i, index) in [RATE, ALPHA].into_iter().enumerate() {
                    close(update.endpoint[index], cross[i] / s * residual, 1e-16);
                    for (j, other) in [RATE, ALPHA].into_iter().enumerate() {
                        close(
                            window.covariance[index][other],
                            expected_prior[i][j] - cross[i] * cross[j] / s,
                            1e-14,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn frozen_gyro_and_native_receiver_equal_full_joint_batch_conditioning() {
        let (config, state, prior) = fixture();
        let mut filter = RateAccelerationFilter::new(config, state, prior, 0.0, 0.04, 3).unwrap();
        filter.mean.raw_rate = [0.12, -0.07, 0.19];
        filter.mean.alpha = [0.6, -0.4, 0.2];
        let (dt, tau) = (0.04, 0.017);
        let accel = [
            [0.03, 0.004, 0.002],
            [0.004, 0.025, -0.001],
            [0.002, -0.001, 0.04],
        ];
        let gyro = [
            [0.002, 0.0001, 0.0],
            [0.0001, 0.003, -0.0002],
            [0.0, -0.0002, 0.0025],
        ];
        let mut window = filter
            .forecast_window(sample(), dt, &accel, Some(tau))
            .unwrap();
        let clone = window.receiver.as_ref().unwrap();
        let mut gnss = receiver_at(&clone.mean, tau, &config);
        gnss.position_e += Vector3::new(0.12, -0.05, 0.03);
        gnss.velocity_e += Vector3::new(0.1, -0.02, 0.07);
        let observation = receiver_model(&clone.mean, sample(), dt, gnss, &config).unwrap();
        let cross_y = multiply(&clone.cross, &transpose(&observation.map));
        let mut sy = multiply(
            &multiply(&observation.map, &clone.covariance),
            &transpose(&observation.map),
        );
        add(&mut sy, &observation.covariance);
        let cross_g: [[f64; 3]; WINDOW] = std::array::from_fn(|i| {
            std::array::from_fn(|j| window.covariance[i][INTEGRAL + j] / dt)
        });
        let sg: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                window.covariance[INTEGRAL + i][INTEGRAL + j] / dt / dt + gyro[i][j]
            })
        });
        let joint_cross: [[f64; 9]; WINDOW] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if j < 3 {
                    cross_g[i][j]
                } else {
                    cross_y[i][j - 3]
                }
            })
        });
        let joint_s: [[f64; 9]; 9] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i < 3 && j < 3 {
                    sg[i][j]
                } else if i >= 3 && j >= 3 {
                    sy[i - 3][j - 3]
                } else if i < 3 {
                    cross_y[INTEGRAL + i][j - 3] / dt
                } else {
                    cross_y[INTEGRAL + j][i - 3] / dt
                }
            })
        });
        let joint_r = std::array::from_fn(|i| {
            if i < 3 {
                f64::from(sample().angular_rate[i]) - window.integral[i] / dt
            } else {
                observation.residual[i - 3]
            }
        });
        let (expected_p, expected_delta) = joseph_oracle(
            &window.covariance,
            &joint_cross,
            &joint_s,
            &joint_r,
            &[false; WINDOW],
        );
        let update = window.condition_gyro(sample(), dt, &gyro, &config).unwrap();
        assert!(
            update.receiver[CLOCK].abs() > 1e-8,
            "fixture must exercise a gyro-induced clock change"
        );
        let clone = window.receiver.as_ref().unwrap();
        let cross = multiply(&clone.cross, &transpose(&observation.map));
        let mut innovation = multiply(
            &multiply(&observation.map, &clone.covariance),
            &transpose(&observation.map),
        );
        add(&mut innovation, &observation.covariance);
        let residual = std::array::from_fn(|i| {
            observation.residual[i] - dot(&observation.map[i], &update.receiver)
        });
        let after = condition(
            &window.covariance,
            &cross,
            &innovation,
            &residual,
            ROWS,
            &[false; WINDOW],
        )
        .unwrap();
        matrix_close(&after.covariance, &expected_p, 2e-13);
        for (i, &value) in expected_delta.iter().enumerate() {
            close(update.endpoint[i] + after.delta[i], value, 5e-14);
        }
        assert!(after.delta[RATE..JOINT].iter().any(|v| v.abs() > 1e-6));
    }

    #[test]
    fn considered_window_clone_cross_matches_explicit_joseph() {
        let (mut config, state, prior) = fixture();
        config.calibration.antenna_height = false;
        config.calibration.mounting = false;
        config.calibration.gyro_correction = false;
        let filter = RateAccelerationFilter::new(config, state, prior, 0.0, 0.03, 2).unwrap();
        let dt = 0.04;
        let mut window = filter
            .forecast_window(
                sample(),
                dt,
                &[[0.02, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.03]],
                Some(0.013),
            )
            .unwrap();
        let clone = window.receiver.as_ref().unwrap();
        const N: usize = WINDOW + JOINT;
        let prior: [[f64; N]; N] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i < WINDOW && j < WINDOW {
                    window.covariance[i][j]
                } else if i >= WINDOW && j >= WINDOW {
                    clone.covariance[i - WINDOW][j - WINDOW]
                } else if i < WINDOW {
                    clone.cross[i][j - WINDOW]
                } else {
                    clone.cross[j][i - WINDOW]
                }
            })
        });
        let cross: [[f64; 3]; N] =
            std::array::from_fn(|i| std::array::from_fn(|j| prior[i][INTEGRAL + j] / dt));
        let noise = [
            [0.01, 0.001, 0.0],
            [0.001, 0.02, -0.002],
            [0.0, -0.002, 0.015],
        ];
        let innovation = std::array::from_fn(|i| {
            std::array::from_fn(|j| prior[INTEGRAL + i][INTEGRAL + j] / dt / dt + noise[i][j])
        });
        let residual =
            std::array::from_fn(|i| f64::from(sample().angular_rate[i]) - window.integral[i] / dt);
        let wm = considered::<WINDOW>(&config);
        let cm = considered::<JOINT>(&config);
        let mask = std::array::from_fn(|i| if i < WINDOW { wm[i] } else { cm[i - WINDOW] });
        let (expected, delta) = joseph_oracle(&prior, &cross, &innovation, &residual, &mask);
        let update = window
            .condition_gyro(sample(), dt, &noise, &config)
            .unwrap();
        let clone = window.receiver.as_ref().unwrap();
        for i in 0..N {
            close(
                if i < WINDOW {
                    update.endpoint[i]
                } else {
                    update.receiver[i - WINDOW]
                },
                delta[i],
                1e-15,
            );
            for j in 0..N {
                let actual = if i < WINDOW && j < WINDOW {
                    window.covariance[i][j]
                } else if i >= WINDOW && j >= WINDOW {
                    clone.covariance[i - WINDOW][j - WINDOW]
                } else if i < WINDOW {
                    clone.cross[i][j - WINDOW]
                } else {
                    clone.cross[j][i - WINDOW]
                };
                close(actual, expected[i][j], 2e-15);
            }
        }
        close(window.covariance[19][19], prior[19][19], 0.0);
        assert!((window.covariance[19][RATE] - prior[19][RATE]).abs() > 1e-8);
    }

    #[test]
    fn common_accel_aperture_error_is_not_redrawn_at_segments_or_receiver() {
        let (config, state, prior) = fixture();
        let (dt, tau, variance) = (0.04, 0.013, 0.02);
        for substeps in [1, 2, 7] {
            let mut filter =
                RateAccelerationFilter::new(config, state, prior, 0.0, 0.0, substeps).unwrap();
            filter.covariance = [[0.0; JOINT]; JOINT];
            let accel = identity::<3>().map(|row| row.map(|v| v * variance));
            let window = filter
                .forecast_window(sample(), dt, &accel, Some(tau))
                .unwrap();
            let clone = window.receiver.as_ref().unwrap();
            for axis in 0..3 {
                close(
                    window.covariance[3 + axis][3 + axis],
                    variance * dt * dt,
                    2e-11,
                );
                close(
                    clone.covariance[3 + axis][3 + axis],
                    variance * tau * tau,
                    2e-12,
                );
                close(clone.cross[3 + axis][3 + axis], variance * dt * tau, 8e-12);
            }
            let gnss = receiver_at(&clone.mean, tau, &config);
            let model = receiver_model(&clone.mean, sample(), dt, gnss, &config).unwrap();
            let cross = multiply(&clone.cross, &transpose(&model.map));
            close(cross[3][3], variance * dt * tau, 8e-12);
        }
    }

    #[test]
    fn receiver_clock_derivative_includes_instantaneous_component_acceleration() {
        let (config, state, prior) = fixture();
        let mut filter = RateAccelerationFilter::new(config, state, prior, 0.0, 0.01, 2).unwrap();
        filter.mean.raw_rate = [0.12, -0.21, 0.31];
        filter.mean.alpha = [0.4, -0.7, 0.2];
        let input = ImuInput {
            specific_force: sample().specific_force,
            angular_rate: Vector3::from_array(filter.mean.raw_rate.map(|v| v as f32)),
        };
        let native = measurement::gnss(&state, input, &config.geometry);
        let model = receiver_model(
            &filter.mean,
            input,
            0.02,
            receiver_at(&filter.mean, 0.01, &config),
            &config,
        )
        .unwrap();
        let derivative = Prediction::new(&state, input, 0.02)
            .unwrap()
            .dense(0.0)
            .unwrap()
            .time_derivative;
        let epsilon = 0.001;
        let shifted = |sign: f64| {
            let state = state
                .inject(&ErrorState::from_fn(|i, _| {
                    (sign * epsilon * f64::from(derivative[i])) as f32
                }))
                .unwrap();
            let input = ImuInput {
                specific_force: input.specific_force,
                angular_rate: Vector3::from_array(std::array::from_fn(|i| {
                    (filter.mean.raw_rate[i] + sign * epsilon * filter.mean.alpha[i]) as f32
                })),
            };
            measurement::gnss(&state, input, &config.geometry)
        };
        let before = shifted(-1.0);
        let after = shifted(1.0);
        let mut held = filter.mean;
        held.alpha = [0.0; 3];
        let held_model = receiver_model(
            &held,
            input,
            0.02,
            receiver_at(&held, 0.01, &config),
            &config,
        )
        .unwrap();
        for row in 0..ROWS {
            let rate_derivative: f64 = (0..3)
                .map(|i| f64::from(native.d[(row, i + 3)]) * filter.mean.alpha[i])
                .sum();
            close(
                model.map[row][CLOCK] - held_model.map[row][CLOCK],
                -rate_derivative,
                2e-15,
            );
            close(
                model.map[row][CLOCK],
                -(after.value[row] - before.value[row]) / (2.0 * epsilon),
                5e-5,
            );
        }
        assert!((model.map[3][CLOCK] - held_model.map[3][CLOCK]).abs() > 0.1);
    }

    #[test]
    fn raw_rate_bias_chain_and_full_reset_preserve_motion_crosses() {
        let (config, state, prior) = fixture();
        let mut filter = RateAccelerationFilter::new(config, state, prior, 0.0, 0.03, 2).unwrap();
        let prediction = Prediction::new(&state, sample(), 0.02).unwrap();
        let (transition, _) = segment_maps(&prediction, 0.02, 0.03);
        for row in transition.iter().take(9) {
            for axis in 0..3 {
                close(row[BIAS + axis] - row[RATE + axis], 0.0, 0.0);
            }
        }
        let model = receiver_model(
            &filter.mean,
            sample(),
            0.02,
            receiver_at(&filter.mean, 0.01, &config),
            &config,
        )
        .unwrap();
        for row in &model.map {
            for axis in 0..3 {
                close(row[BIAS + axis] - row[RATE + axis], 0.0, 0.0);
            }
        }
        // Include nonzero alpha/navigation cross terms in the reset oracle.
        for i in 0..JOINT {
            for j in 0..JOINT {
                filter.covariance[i][j] += (i as f64 + 1.0) * (j as f64 + 1.0) * 1e-6;
            }
        }
        let before = filter.covariance;
        let nav_error = std::array::from_fn(|i| 0.001 * (i as f64 - 10.0));
        let rate_error = [0.02, -0.03, 0.01];
        let alpha_error = [0.04, 0.02, -0.015];
        let score = filter
            .motion_joint_nees(&nav_error, &rate_error, &alpha_error)
            .unwrap();
        let mut delta = [0.0; JOINT];
        delta[6..9].copy_from_slice(&[0.12, -0.08, 0.05]);
        delta[15..18].copy_from_slice(&[-0.1, 0.06, 0.09]);
        let reset = reset_jacobian(&ErrorState::from_fn(|i, _| delta[i] as f32));
        let mut full_reset = identity::<JOINT>();
        for i in 0..NAV {
            for j in 0..NAV {
                full_reset[i][j] = f64::from(reset[(i, j)]);
            }
        }
        let expected = multiply(&multiply(&full_reset, &before), &transpose(&full_reset));
        let transported_error = std::array::from_fn(|i| {
            (0..NAV)
                .map(|j| f64::from(reset[(i, j)]) * nav_error[j])
                .sum()
        });
        filter.inject_and_reset(&delta).unwrap();
        matrix_close(&filter.covariance, &expected, 2e-16);
        close(
            filter
                .motion_joint_nees(&transported_error, &rate_error, &alpha_error)
                .unwrap(),
            score,
            5e-13,
        );
        filter.covariance[0][1] = 10.0;
        filter.covariance[1][0] = 10.0;
        assert!(
            filter
                .motion_joint_nees(&[0.0; NAV], &[0.0; 3], &[0.0; 3])
                .is_err()
        );
    }

    #[test]
    fn endpoint_receiver_clones_need_no_bridge_jitter_and_gyro_noise_is_used_once() {
        let (config, state, prior) = fixture();
        let input = ImuInput {
            specific_force: sample().specific_force,
            angular_rate: Vector3::from_array(std::array::from_fn(|i| -state.b_omega[i])),
        };
        let dt = 0.02;
        for tau in [0.0, 0.01, dt] {
            let mut filter =
                RateAccelerationFilter::new(config, state, prior, 0.0, 0.0, 2).unwrap();
            let window = filter
                .forecast_window(input, dt, &[[0.0; 3]; 3], Some(tau))
                .unwrap();
            let clone = window.receiver.as_ref().unwrap();
            let report = filter
                .step(
                    ImuInterval {
                        start_s: 0.0,
                        end_s: dt,
                        input,
                    },
                    Observations {
                        gnss: Some(receiver_at(&clone.mean, tau, &config)),
                        constraints: ConstraintValidity::default(),
                    },
                )
                .unwrap();
            assert!(!report.timing_rejected);
            assert_eq!(report.diagnostics.accepted_rows, 6);
            assert_eq!(filter.motion_snapshot().epoch_s, dt);
            assert!(filter.gyro_diagnostic().unwrap().nis.is_finite());
        }
        let mut no_nav_prior = RateAccelerationFilter::new(
            config,
            state,
            Udu::from_diagonal(Vector::zeros()).unwrap(),
            0.0,
            0.0,
            1,
        )
        .unwrap();
        for axis in 0..3 {
            no_nav_prior.covariance[ALPHA + axis][ALPHA + axis] = 0.0;
        }
        let prediction = Prediction::new(&state, input, dt as f32).unwrap();
        let b = prediction.input_jacobian();
        let sample_variance = f64::from(config.noise.imu.intensity()[(5, 5)]) / dt;
        let posterior_rate_variance = sample_variance / (1.0 + sample_variance);
        let expected = (0..3)
            .map(|i| f64::from(b[(8, 3 + i)]).powi(2) * posterior_rate_variance)
            .sum::<f64>();
        no_nav_prior
            .step(
                ImuInterval {
                    start_s: 0.0,
                    end_s: dt,
                    input,
                },
                Observations::default(),
            )
            .unwrap();
        close(no_nav_prior.covariance[8][8], expected, 1e-16);
        close(
            no_nav_prior.motion_snapshot().covariance[2][2],
            posterior_rate_variance,
            1e-14,
        );
    }

    #[test]
    fn unsupported_models_and_invalid_steps_are_explicit_and_transactional() {
        let (mut config, state, prior) = fixture();
        assert!(RateAccelerationFilter::new(config, state, prior, 0.0, 0.01, 0).is_err());
        let mut filter = RateAccelerationFilter::new(config, state, prior, 0.0, 0.01, 2).unwrap();
        let before = filter.clone();
        assert!(
            filter
                .step(
                    ImuInterval {
                        start_s: 0.0,
                        end_s: 0.02,
                        input: sample()
                    },
                    Observations {
                        gnss: None,
                        constraints: ConstraintValidity {
                            rear_axle: true,
                            gyro_turn: false
                        }
                    }
                )
                .is_err()
        );
        assert_eq!(filter.mean.navigation, before.mean.navigation);
        assert_eq!(filter.mean.raw_rate, before.mean.raw_rate);
        assert_eq!(filter.mean.alpha, before.mean.alpha);
        assert_eq!(filter.covariance, before.covariance);
        assert_eq!(filter.epoch_s, before.epoch_s);
        assert!(filter.gyro_diagnostic.is_none());
        config.noise.bias_clock =
            SpectralDensity::diagonal(Vector::from_array([0.0, 0.0, 0.0, 1e-9, 0.0, 0.0, 0.0]))
                .unwrap();
        assert!(RateAccelerationFilter::new(config, state, prior, 0.0, 0.01, 2).is_err());
        config.noise.bias_clock = SpectralDensity::diagonal(Vector::zeros()).unwrap();
        let mut intensity = Matrix::<6, 6>::eye();
        intensity[(0, 3)] = 0.1;
        intensity[(3, 0)] = 0.1;
        config.noise.imu = SpectralDensity::correlated(intensity).unwrap();
        assert!(RateAccelerationFilter::new(config, state, prior, 0.0, 0.01, 2).is_err());
    }
}
