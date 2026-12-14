//! Bounded acquisition-time scheduling and geodetic adapters for navigation.
use crate::diagnostics::*;
use crate::fusion_types::*;
use crate::navigation::covariance::Udu;
use crate::navigation::initialization::motion::MotionAlignment;
use crate::navigation::initialization::{GravityObservation, refine_gravity_prior_with_policy};
use crate::navigation::math::{self, Car, Ecef, Ned, Position, Rotation, Sensor, Vector3};
use crate::navigation::prediction::ImuInput;
use crate::navigation::{
    self, ConstraintValidity, GnssObservation, ImuInterval, MeasurementCovariance,
    NavigationFilter, NominalState, Observations, Phase, StepReport,
};

const IMU_CAPACITY: usize = 64;
const GNSS_CAPACITY: usize = 8;
// At most one completed qualification window per retained raw aperture, plus
// the preceding window whose independent following gyro aperture is retained.
const GRAVITY_CAPACITY: usize = IMU_CAPACITY + 1;

#[derive(Clone, Copy, Debug, Default)]
struct GravityWindow {
    mean_specific_force: [f32; 3],
    mean_angular_rate: [f32; 3],
    duration_s: f32,
    end_s: f64,
}

#[derive(Clone, Copy, Debug)]
struct Anchor {
    position: Position<Ecef>,
    q_en: Rotation<Ecef, Ned>,
    lla: [f64; 3],
}
#[derive(Clone, Copy, Debug)]
struct BufferedImu {
    interval: ImuInterval,
    measured_aperture_s: f32,
    validity: ConstraintValidity,
}

#[derive(Clone, Copy, Debug, Default)]
struct TurnQualification {
    integral: [f32; 3],
    duration_s: f32,
    qualified: bool,
}

#[derive(Debug)]
pub struct SensorFusion {
    config: Config,
    filter: Option<NavigationFilter>,
    anchor: Option<Anchor>,
    imu: [Option<BufferedImu>; IMU_CAPACITY],
    imu_head: usize,
    imu_len: usize,
    gnss: [Option<GnssObservation>; GNSS_CAPACITY],
    gnss_len: usize,
    latest_imu: Option<ImuSample>,
    latest_gnss: Option<GnssSample>,
    gravity_sum: [f32; 3],
    gravity_gyro_sum: [f32; 3],
    gravity_duration_s: f32,
    gravity: [GravityWindow; GRAVITY_CAPACITY],
    gravity_head: usize,
    gravity_len: usize,
    stationary_gyro_reference: Option<GravityWindow>,
    motion_alignment: Option<MotionAlignment>,
    last_alignment_fix_s: Option<f64>,
    report: Option<StepReport>,
    fault: Option<RuntimeError>,
    initial_epoch_s: f64,
    last_accepted_gnss_s: Option<f64>,
    // Receiver health persists between fixes, independently of IMU step reports
    // and of whether another block from the same fix was accepted.
    last_gnss_rejection_mask: u32,
    turn_angle_rad: f32,
    turn_qualification: TurnQualification,
    distance_m: f32,
}

impl Default for SensorFusion {
    fn default() -> Self {
        Self::new()
    }
}
impl SensorFusion {
    /// Recorded-data baseline. A deployment supplies its characterized Config.
    pub fn new() -> Self {
        Self::with_config(Config::default()).expect("valid built-in navigation profile")
    }
    pub fn with_mount_q_cs(q_cs: [f32; 4]) -> Result<Self, RuntimeError> {
        let mut config = Config::default();
        config.initialization.mount_mode = MountMode::Manual(q_cs);
        Self::with_config(config)
    }
    pub fn with_config(config: Config) -> Result<Self, RuntimeError> {
        config
            .filter
            .validate()
            .map_err(|_| RuntimeError::InvalidConfiguration)?;
        let i = &config.initialization;
        let positive = [
            i.gravity_duration_s,
            i.max_stationary_speed_mps,
            i.max_stationary_gyro_radps,
            i.stationary_gyro_change_gate,
            i.max_gravity_error_mps2,
            i.coarse_tilt_sigma_rad,
            i.minimum_turn_angle_rad,
            i.motion_yaw_sigma_rad,
            i.motion_window_max_s,
            config.constraints.turn_qualification_s,
            config.constraints.turn_confidence_sigma,
            config.health.gnss_stale_s,
            config.health.position_sigma_m,
            config.health.velocity_sigma_mps,
            config.health.attitude_sigma_rad,
        ];
        if positive.iter().any(|x| !x.is_finite() || *x <= 0.)
            || i.prior_std.iter().any(|x| !x.is_finite() || *x < 0.)
            || i.heading_prior_rad.is_some_and(|x| !x.is_finite())
            || !i.gravity_residual_std_mps2.is_finite()
            || i.gravity_residual_std_mps2 < 0.
            || ![
                i.delay_s,
                i.antenna_height_m,
                i.rear_axle_distance_m,
                config.constraints.min_turn_rate_radps,
            ]
            .iter()
            .all(|x| x.is_finite())
            || config.constraints.min_turn_rate_radps < 0.
            || !config.timing.buffer_latency_s.is_finite()
            || config.timing.buffer_latency_s < 0.
        {
            return Err(RuntimeError::InvalidConfiguration);
        }
        if let MountMode::Manual(q) = i.mount_mode
            && Rotation::<Car, Sensor>::new(q).is_none()
        {
            return Err(RuntimeError::InvalidConfiguration);
        }
        Ok(Self {
            config,
            filter: None,
            anchor: None,
            imu: [None; IMU_CAPACITY],
            imu_head: 0,
            imu_len: 0,
            gnss: [None; GNSS_CAPACITY],
            gnss_len: 0,
            latest_imu: None,
            latest_gnss: None,
            gravity_sum: [0.; 3],
            gravity_gyro_sum: [0.; 3],
            gravity_duration_s: 0.,
            gravity: [GravityWindow::default(); GRAVITY_CAPACITY],
            gravity_head: 0,
            gravity_len: 0,
            stationary_gyro_reference: None,
            motion_alignment: None,
            last_alignment_fix_s: None,
            report: None,
            fault: None,
            initial_epoch_s: 0.,
            last_accepted_gnss_s: None,
            last_gnss_rejection_mask: 0,
            turn_angle_rad: 0.,
            turn_qualification: TurnQualification::default(),
            distance_m: 0.,
        })
    }

    /// Production initialization from a supplied joint prior. Its epoch is exact;
    /// no stationary or course assumptions are imposed by this entry point.
    pub fn from_prior(
        config: Config,
        state: NominalState,
        prior: Udu<21>,
        epoch_s: f64,
    ) -> Result<Self, RuntimeError> {
        let mut out = Self::with_config(config)?;
        let lla = math::ecef_to_geodetic(state.x_e).ok_or(RuntimeError::InvalidInput)?;
        let q_en = math::ned_to_ecef(lla[0], lla[1]).ok_or(RuntimeError::InvalidInput)?;
        out.anchor = Some(Anchor {
            position: state.x_e,
            q_en,
            lla: [lla[0].to_degrees(), lla[1].to_degrees(), lla[2]],
        });
        out.filter = Some(NavigationFilter::new(config.filter, state, prior, epoch_s)?);
        out.initial_epoch_s = epoch_s;
        Ok(out)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn navigation(&self) -> Option<&NavigationFilter> {
        self.filter.as_ref()
    }
    pub fn diagnostics(&self) -> Option<StepReport> {
        self.report
    }
    pub fn mount_q_cs(&self) -> Option<[f32; 4]> {
        Some(self.filter.as_ref()?.state().q_cs.quaternion())
    }
    pub fn mount_ready(&self) -> bool {
        self.filter
            .as_ref()
            .is_some_and(|f| f.phase() == Phase::Navigation)
    }
    pub fn anchor_lla_debug(&self) -> Option<[f32; 3]> {
        Some(self.anchor?.lla.map(|x| x as f32))
    }
    pub fn position_lla_f64(&self) -> Option<[f64; 3]> {
        let p = math::ecef_to_geodetic(self.filter.as_ref()?.state().x_e)?;
        Some([p[0].to_degrees(), p[1].to_degrees(), p[2]])
    }
    pub fn position_lla(&self) -> Option<[f32; 3]> {
        Some(self.position_lla_f64()?.map(|x| x as f32))
    }

    pub fn process_imu(&mut self, sample: ImuSample) -> Update {
        let previous_epoch = self.latest_imu.map(|previous| previous.t_s);
        let previous_qualification = self.turn_qualification;
        let validity = self.profile_constraints(sample);
        let update = self.process_imu_with_constraints(sample, validity);
        // Admission can reject a retryable packet before consuming its epoch.
        // A consumed input still contributes to qualification if a later core
        // operation fails; only unconsumed inputs restore the previous window.
        if self.latest_imu.map(|latest| latest.t_s) == previous_epoch {
            self.turn_qualification = previous_qualification;
        }
        update
    }

    /// Per-aperture applicability may come from vehicle/suspension/slip status.
    /// Invalid constraints contribute no rows; a small residual is not proof of validity.
    pub fn process_imu_with_constraints(
        &mut self,
        sample: ImuSample,
        validity: ConstraintValidity,
    ) -> Update {
        let ready = self.mount_ready();
        let started = self.filter.is_some();
        let result = self.accept_imu(sample, validity);
        self.finish(result.err(), ready, started)
    }
    pub fn process_gnss(&mut self, sample: GnssSample) -> Update {
        let ready = self.mount_ready();
        let started = self.filter.is_some();
        let result = self.accept_gnss(sample);
        self.finish(result.err(), ready, started)
    }

    /// Flushes buffered physical apertures after the input stream has ended.
    /// No fictitious stationary measurements or covariance resets are added.
    pub fn end_trip(&mut self) -> Update {
        let ready = self.mount_ready();
        let started = self.filter.is_some();
        let error = self.drain(f64::INFINITY).err();
        self.finish(error, ready, started)
    }

    /// Nominal output without covariance work. The filter never reanchors ECEF.
    pub fn motion(&self) -> Option<NavigationMotion> {
        let filter = self.filter.as_ref()?;
        let state = filter.state();
        let anchor = self.anchor?;
        let q_ne = anchor.q_en.inverse();
        let c_ne = q_ne.matrix();
        let delta = core::array::from_fn(|k| {
            (state.x_e.components[k] - anchor.position.components[k]) as f32
        });
        let position = math::mat_vec(c_ne, delta);
        Some(NavigationMotion {
            epoch_s: filter.epoch_s(),
            position_ned_m: position,
            velocity_n: q_ne.rotate(state.v_e).components,
            q_nc: q_ne.compose(&state.car_attitude()).quaternion(),
            mount_q_cs: state.q_cs.quaternion(),
            accelerometer_correction: state.b_f.components,
            gyro_correction: state.b_omega.components,
        })
    }

    /// Nominal output with the complete display covariance, on demand.
    ///
    /// Only position, velocity and attitude rows change coordinates. Project
    /// those square-root rows directly, then form their symmetric Gram matrix.
    /// The display matrix is never refactorized into an unused UDU factor.
    pub fn solution(&self) -> Option<NavigationSolution> {
        let motion = self.motion()?;
        let filter = self.filter.as_ref()?;
        let c_ne = self.anchor?.q_en.inverse().matrix();
        let c_nc = math::rotation_matrix(motion.q_nc);
        let mut factor = filter.covariance().square_root();
        for column in 0..21 {
            for block in [0, 3] {
                let original = core::array::from_fn(|r| factor[block + r][column]);
                let projected = math::mat_vec(c_ne, original);
                for r in 0..3 {
                    factor[block + r][column] = projected[r];
                }
            }
            let sensor = math::mat_vec(c_ne, core::array::from_fn(|r| factor[6 + r][column]));
            let mount = math::mat_vec(c_nc, core::array::from_fn(|r| factor[15 + r][column]));
            for r in 0..3 {
                factor[6 + r][column] = sensor[r] - mount[r];
            }
        }
        let mut covariance = [[0.0; 21]; 21];
        for r in 0..21 {
            for c in r..21 {
                let value = navigation::covariance::dot(&factor[r], &factor[c]);
                if !value.is_finite() {
                    return None;
                }
                covariance[r][c] = value;
                covariance[c][r] = value;
            }
        }
        Some(NavigationSolution {
            epoch_s: motion.epoch_s,
            position_ned_m: motion.position_ned_m,
            velocity_n: motion.velocity_n,
            q_nc: motion.q_nc,
            mount_q_cs: motion.mount_q_cs,
            accelerometer_correction: motion.accelerometer_correction,
            gyro_correction: motion.gyro_correction,
            covariance,
        })
    }

    pub fn health(&self) -> FusionHealth {
        let Some(filter) = self.filter.as_ref() else {
            return FusionHealth {
                state: if self.latest_imu.is_some() {
                    FusionState::Initializing
                } else {
                    FusionState::NotReady
                },
                reason_mask: FUSION_HEALTH_REASON_NOT_INITIALIZED,
                ..FusionHealth::default()
            };
        };
        let variance = filter.covariance().variances();
        let limits = self.config.health;
        // Health describes the reported car attitude, including the mounting
        // uncertainty and its correlation with the sensor attitude.
        let attitude_variance = self.anchor.and_then(|anchor| {
            let q_ne = anchor.q_en.inverse();
            let c_ne = q_ne.matrix();
            let c_nc = q_ne.compose(&filter.state().car_attitude()).matrix();
            let mut map = [[0.; 21]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    map[r][6 + c] = c_ne[r][c];
                    map[r][15 + c] = -c_nc[r][c];
                }
            }
            filter.covariance().projected_variances(&map).ok()
        });
        let attitude_sigma = attitude_variance.map_or(f32::INFINITY, |v| max_sigma(&v));
        let mount_sigma = max_sigma(&variance[15..18]);
        let processing_numeric_failure = matches!(
            self.fault,
            Some(RuntimeError::Filter(
                navigation::FilterError::Model(_) | navigation::FilterError::Numerical(_)
            ))
        );
        let numeric_bad = processing_numeric_failure
            || attitude_variance.is_none()
            || !variance.iter().all(|x| x.is_finite() && *x >= 0.);
        let uncertain = max_sigma(&variance[0..3]) > limits.position_sigma_m
            || max_sigma(&variance[3..6]) > limits.velocity_sigma_mps
            || attitude_sigma > limits.attitude_sigma_rad;
        let stale = self
            .last_accepted_gnss_s
            .is_none_or(|t| filter.epoch_s() - t > f64::from(limits.gnss_stale_s));
        let gnss_rejecting = self.last_gnss_rejection_mask != 0;
        let stopped = self.fault.is_some();
        let mut reasons = 0;
        if !self.mount_ready() {
            reasons |= FUSION_HEALTH_REASON_MOUNT_NOT_READY;
        }
        if stale {
            reasons |= FUSION_HEALTH_REASON_GNSS_STALE;
        }
        if gnss_rejecting {
            reasons |= FUSION_HEALTH_REASON_GNSS_REJECTING;
        }
        if uncertain {
            reasons |= FUSION_HEALTH_REASON_COVARIANCE_HIGH;
        }
        if numeric_bad {
            reasons |= FUSION_HEALTH_REASON_NUMERIC_INVALID;
        }
        if self.fault == Some(RuntimeError::ImuGap) {
            reasons |= FUSION_HEALTH_REASON_SLEEP_GAP;
        }
        let usable = !numeric_bad && !uncertain && !stopped;
        if !usable {
            reasons |= FUSION_HEALTH_REASON_NAV_UNUSABLE;
        }
        let state = if stopped {
            FusionState::AwaitingGnssReseed
        } else if !usable || gnss_rejecting {
            FusionState::Degraded
        } else if stale {
            FusionState::DegradedDeadReckoning
        } else if !self.mount_ready() {
            FusionState::Initializing
        } else {
            FusionState::Running
        };
        FusionHealth {
            state,
            running: usable,
            stable: false,
            degraded: !usable || stale || gnss_rejecting,
            navigation_usable: usable,
            reason_mask: reasons,
            metrics: FusionHealthMetrics {
                post_init_time_s: (filter.epoch_s() - self.initial_epoch_s) as f32,
                distance_m: self.distance_m,
                mount_sigma_max_deg: mount_sigma.to_degrees(),
                attitude_sigma_max_deg: attitude_sigma.to_degrees(),
                recent_gnss_issue_count: u32::from(gnss_rejecting),
                ..FusionHealthMetrics::default()
            },
        }
    }

    fn finish(
        &mut self,
        error: Option<RuntimeError>,
        was_ready: bool,
        was_initialized: bool,
    ) -> Update {
        // Rejected packets do not poison the stream. A missing physical input
        // or a failed core step is sticky until a new valid prior is supplied.
        // The core-step path records its exact root cause inside drain().
        if error == Some(RuntimeError::ImuGap) && self.fault.is_none() {
            self.fault = error;
        }
        let health = self.health();
        let event = self.report.map_or(0, |r| {
            u32::from(r.diagnostics.rejected_mask() & 3) | if r.timing_rejected { 3 } else { 0 }
        });
        Update {
            state: health.state,
            mount_ready: self.mount_ready(),
            mount_ready_changed: was_ready != self.mount_ready(),
            navigation_usable: health.navigation_usable,
            navigation_started: !was_initialized && self.filter.is_some(),
            mount_q_cs: self.mount_q_cs(),
            gnss_event_mask: event,
            error,
        }
    }

    fn profile_constraints(&mut self, sample: ImuSample) -> ConstraintValidity {
        let policy = self.config.constraints;
        if !policy.gyro_turn {
            return ConstraintValidity {
                rear_axle: policy.rear_axle,
                gyro_turn: false,
            };
        }
        // A completed window establishes rotation for following apertures. A
        // noisy instantaneous gyro value is not evidence of mounting-tilt
        // observability. This changes applicability only, never the raw inputs.
        let turn_qualified = self.turn_qualification.qualified;
        let rate = self.filter.as_ref().map_or(0., |f| {
            let state = f.state();
            let corrected = math::add(sample.gyro_radps, state.b_omega.components);
            let earth_s = state
                .q_es
                .inverse()
                .rotate(Vector3::new(math::EARTH_RATE))
                .components;
            state
                .q_cs
                .rotate(Vector3::new(math::sub(corrected, earth_s)))
                .components[2]
                .abs()
        });
        if let (Some(filter), Some(previous)) = (self.filter.as_ref(), self.latest_imu) {
            let duration = (sample.t_s - previous.t_s) as f32;
            if self.fault.is_none()
                && duration > 0.
                && duration <= self.config.filter.max_interval_s
                && sample
                    .gyro_radps
                    .iter()
                    .chain(&sample.accel_mps2)
                    .all(|x| x.is_finite())
            {
                for axis in 0..3 {
                    self.turn_qualification.integral[axis] += sample.gyro_radps[axis] * duration;
                }
                self.turn_qualification.duration_s += duration;
                let window = self.turn_qualification;
                if window.duration_s >= policy.turn_qualification_s {
                    let input = ImuInput {
                        specific_force: [0.; 3],
                        angular_rate: window.integral.map(|v| v / window.duration_s),
                    };
                    let model =
                        navigation::measurement::gyro_turn::axial_rate(filter.state(), input);
                    let state_variance = filter
                        .covariance()
                        .projected_variances(&model.h)
                        .map_or(f32::INFINITY, |v| v[0]);
                    let noise = self.config.filter.noise.imu.factor();
                    let mean_variance = (0..6)
                        .map(|column| {
                            let value = (0..6)
                                .map(|k| model.d[0][k] * noise[k][column])
                                .sum::<f32>();
                            value * value / window.duration_s
                        })
                        .sum::<f32>();
                    // The current state can share noise with the completed
                    // window. The sum of standard deviations bounds their
                    // combined uncertainty without assuming independence.
                    let lower_rate = (model.value[0] as f32).abs()
                        - policy.turn_confidence_sigma
                            * (crate::float::sqrtf(state_variance)
                                + crate::float::sqrtf(mean_variance));
                    self.turn_qualification = TurnQualification {
                        qualified: lower_rate >= policy.min_turn_rate_radps,
                        ..TurnQualification::default()
                    };
                }
            }
        }
        ConstraintValidity {
            rear_axle: policy.rear_axle,
            gyro_turn: policy.gyro_turn && turn_qualified && rate >= policy.min_turn_rate_radps,
        }
    }

    fn accept_imu(
        &mut self,
        sample: ImuSample,
        validity: ConstraintValidity,
    ) -> Result<(), RuntimeError> {
        if !sample.t_s.is_finite()
            || !sample
                .gyro_radps
                .iter()
                .chain(&sample.accel_mps2)
                .all(|x| x.is_finite())
        {
            return Err(RuntimeError::InvalidInput);
        }
        if let Some(error) = self.fault {
            return Err(error);
        }
        if self.latest_imu.is_some_and(|p| sample.t_s <= p.t_s) {
            return Err(RuntimeError::NonMonotonicInput);
        }
        if self.filter.is_some() && self.imu_len == IMU_CAPACITY {
            return Err(RuntimeError::BufferFull);
        }
        let previous = self.latest_imu;
        if previous.is_none()
            && self.filter.as_ref().is_some_and(|f| {
                sample.t_s - f.epoch_s() > f64::from(self.config.filter.max_interval_s)
            })
        {
            return Err(RuntimeError::ImuGap);
        }
        let had_gravity = self.gravity_len > 0;
        if let Some(previous) = previous {
            let duration = (sample.t_s - previous.t_s) as f32;
            if duration > self.config.filter.max_interval_s && self.filter.is_some() {
                return Err(RuntimeError::ImuGap);
            }
            if self.filter.is_none() {
                if duration > self.config.filter.max_interval_s {
                    self.motion_alignment = None;
                    self.clear_gravity_qualification();
                }
                self.accumulate_gravity(sample, duration);
            }
        }
        self.latest_imu = Some(sample);
        if let Some(previous) = previous {
            // Gravity-window samples are consumed only by the initialization
            // likelihood. Later raw apertures are retained until an exact-epoch
            // prior can be initialized from a receiver fix.
            if self.filter.is_some() || self.motion_alignment.is_some() || had_gravity {
                if self.imu_len == IMU_CAPACITY {
                    // Before any navigation prior exists this is a bounded raw
                    // input history, not discarded estimator information.
                    self.imu[self.imu_head] = None;
                    self.imu_head = (self.imu_head + 1) % IMU_CAPACITY;
                    self.imu_len -= 1;
                }
                let epoch = self.filter.as_ref().map_or(previous.t_s, |f| f.epoch_s());
                let start = previous.t_s.max(epoch);
                if sample.t_s > start {
                    let interval = ImuInterval {
                        start_s: start,
                        end_s: sample.t_s,
                        input: ImuInput {
                            specific_force: sample.accel_mps2,
                            angular_rate: sample.gyro_radps,
                        },
                    };
                    let index = (self.imu_head + self.imu_len) % IMU_CAPACITY;
                    self.imu[index] = Some(BufferedImu {
                        interval,
                        measured_aperture_s: (sample.t_s - previous.t_s) as f32,
                        validity,
                    });
                    self.imu_len += 1;
                }
            }
        } else if let Some(filter) = self.filter.as_ref()
            && sample.t_s > filter.epoch_s()
        {
            // An explicitly supplied prior may precede the first interval.
            let interval = ImuInterval {
                start_s: filter.epoch_s(),
                end_s: sample.t_s,
                input: ImuInput {
                    specific_force: sample.accel_mps2,
                    angular_rate: sample.gyro_radps,
                },
            };
            let index = (self.imu_head + self.imu_len) % IMU_CAPACITY;
            self.imu[index] = Some(BufferedImu {
                interval,
                measured_aperture_s: (sample.t_s - filter.epoch_s()) as f32,
                validity,
            });
            self.imu_len += 1;
        }
        if self.filter.is_none()
            && let Some(gnss) = self.latest_gnss
        {
            self.try_initialize(gnss)?;
        }
        if self.filter.is_some() {
            self.drain(sample.t_s - self.config.timing.buffer_latency_s)
        } else {
            self.drain_alignment(sample.t_s - self.config.timing.buffer_latency_s)?;
            Ok(())
        }
    }

    fn accept_gnss(&mut self, sample: GnssSample) -> Result<(), RuntimeError> {
        let observation = to_ecef(sample)?;
        if let Some(error) = self.fault {
            return Err(error);
        }
        if self.latest_gnss.is_some_and(|g| sample.t_s <= g.t_s) {
            return Err(RuntimeError::NonMonotonicInput);
        }
        if self.filter.is_none() {
            self.latest_gnss = Some(sample);
            if !stationary_gnss(sample, self.config.initialization.max_stationary_speed_mps) {
                self.clear_gravity_qualification();
            }
            return self.try_initialize(sample);
        }
        let filter = self
            .filter
            .as_ref()
            .ok_or(RuntimeError::RequiresInitialization)?;
        if sample.t_s - f64::from(filter.state().delay_s) <= filter.epoch_s() {
            return Err(RuntimeError::ObservationTooLate);
        }
        if self.gnss_len == GNSS_CAPACITY {
            return Err(RuntimeError::BufferFull);
        }
        self.gnss[self.gnss_len] = Some(observation);
        self.gnss_len += 1;
        self.latest_gnss = Some(sample);
        Ok(())
    }

    fn clear_gravity_qualification(&mut self) {
        self.gravity_sum = [0.; 3];
        self.gravity_gyro_sum = [0.; 3];
        self.gravity_duration_s = 0.;
        self.gravity_head = 0;
        self.gravity_len = 0;
        if self.motion_alignment.is_none() {
            self.stationary_gyro_reference = None;
            self.imu.fill(None);
            self.imu_head = 0;
            self.imu_len = 0;
        }
    }

    fn accumulate_gravity(&mut self, sample: ImuSample, duration: f32) {
        let i = self.config.initialization;
        let stationary = self
            .latest_gnss
            .is_some_and(|g| stationary_gnss(g, i.max_stationary_speed_mps))
            && norm(sample.gyro_radps) <= i.max_stationary_gyro_radps
            && (norm(sample.accel_mps2) - 9.80665).abs() <= i.max_gravity_error_mps2
            && duration <= self.config.filter.max_interval_s;
        if !stationary {
            self.clear_gravity_qualification();
            return;
        }
        for k in 0..3 {
            self.gravity_sum[k] += sample.accel_mps2[k] * duration;
            self.gravity_gyro_sum[k] += sample.gyro_radps[k] * duration;
        }
        self.gravity_duration_s += duration;
        if self.gravity_duration_s >= i.gravity_duration_s {
            let window = GravityWindow {
                mean_specific_force: self.gravity_sum.map(|v| v / self.gravity_duration_s),
                mean_angular_rate: self.gravity_gyro_sum.map(|v| v / self.gravity_duration_s),
                duration_s: self.gravity_duration_s,
                end_s: sample.t_s,
            };
            if self
                .stationary_gyro_reference
                .is_some_and(|previous| !stationary_gyro_compatible(previous, window, &self.config))
            {
                // A speed/magnitude gate can admit body rocking or creeping.
                // Do not replace the quiet bias/gravity observation with an
                // incompatible window, or condition any estimator covariance
                // on the selection. Keep the pending motion experiment and
                // its last accepted gyro reference.
                self.clear_gravity_qualification();
                return;
            }
            self.stationary_gyro_reference = Some(window);
            let index = if self.gravity_len == GRAVITY_CAPACITY {
                let index = self.gravity_head;
                self.gravity_head = (self.gravity_head + 1) % GRAVITY_CAPACITY;
                index
            } else {
                let index = (self.gravity_head + self.gravity_len) % GRAVITY_CAPACITY;
                self.gravity_len += 1;
                index
            };
            self.gravity[index] = window;
            self.gravity_sum = [0.; 3];
            self.gravity_gyro_sum = [0.; 3];
            self.gravity_duration_s = 0.;
        }
    }

    /// Advance only completed apertures. A pending receiver fix stays inside
    /// the retained raw history, just as it does during normal navigation.
    fn drain_alignment(&mut self, watermark: f64) -> Result<(), RuntimeError> {
        while self.motion_alignment.is_some() && self.imu_len > 0 {
            let entry = self.imu[self.imu_head].ok_or(RuntimeError::InvalidInput)?;
            if entry.interval.end_s > watermark {
                break;
            }
            let alignment = self
                .motion_alignment
                .as_mut()
                .ok_or(RuntimeError::InvalidInput)?;
            if entry.interval.end_s > alignment.epoch_s() {
                let interval = ImuInterval {
                    start_s: alignment.epoch_s().max(entry.interval.start_s),
                    ..entry.interval
                };
                if interval.start_s > alignment.epoch_s() {
                    self.motion_alignment = None;
                    self.clear_gravity_qualification();
                    return Ok(());
                }
                alignment
                    .propagate(interval, entry.measured_aperture_s)
                    .map_err(initialization_error)?;
            }
            self.imu[self.imu_head] = None;
            self.imu_head = (self.imu_head + 1) % IMU_CAPACITY;
            self.imu_len -= 1;
        }
        Ok(())
    }

    fn try_motion_alignment(&mut self, gnss: GnssSample) -> Result<(), RuntimeError> {
        if self.last_alignment_fix_s == Some(gnss.t_s)
            || gnss.velocity_mode == VelocityMode::Unavailable
        {
            return Ok(());
        }
        let config = self.config.initialization;
        let epoch = gnss.t_s - f64::from(config.delay_s);
        if self.latest_imu.is_none_or(|imu| imu.t_s < epoch) {
            return Ok(());
        }
        let observation = to_ecef(gnss)?;
        let quiet = stationary_gnss(gnss, config.max_stationary_speed_mps);
        let gravity = (0..self.gravity_len)
            .rev()
            .map(|offset| self.gravity[(self.gravity_head + offset) % GRAVITY_CAPACITY])
            .find(|window| window.end_s <= epoch);

        // Refresh the starting epoch while stopped. This is a new alignment
        // experiment, not repeated conditioning of a navigation covariance.
        if quiet && let Some(gravity) = gravity {
            self.motion_alignment = Some(
                MotionAlignment::new(
                    observation,
                    gravity.mean_specific_force,
                    gravity.mean_angular_rate,
                    gravity.duration_s,
                    self.config,
                )
                .map_err(initialization_error)?,
            );
            self.last_alignment_fix_s = Some(gnss.t_s);
            self.discard_imu_through(epoch);
            return Ok(());
        }
        let Some(alignment) = self.motion_alignment.as_ref() else {
            self.last_alignment_fix_s = Some(gnss.t_s);
            return Ok(());
        };
        if epoch < alignment.epoch_s() {
            return Err(RuntimeError::ObservationTooLate);
        }
        self.drain_alignment(epoch)?;
        let Some(mut trial) = self.motion_alignment.clone() else {
            return Ok(());
        };
        let mut finish_epoch = epoch;
        if trial.epoch_s() < epoch {
            let Some(entry) = self.imu[self.imu_head] else {
                return Ok(());
            };
            if entry.interval.start_s > trial.epoch_s() || entry.interval.end_s < epoch {
                return Ok(());
            }
            trial
                .propagate(
                    ImuInterval {
                        start_s: trial.epoch_s(),
                        end_s: epoch,
                        input: entry.interval.input,
                    },
                    entry.measured_aperture_s,
                )
                .map_err(initialization_error)?;
            finish_epoch = entry.interval.end_s;
        }
        self.last_alignment_fix_s = Some(gnss.t_s);
        let Some((state, covariance)) = trial
            .finish(observation, config.motion_yaw_sigma_rad, finish_epoch)
            .map_err(initialization_error)?
        else {
            if epoch - trial.start_s() >= f64::from(config.motion_window_max_s) {
                // Creep can precede useful acceleration for many seconds.
                // Restart only the velocity-comparison span; keep the original
                // gravity, relative attitude and correction uncertainty.
                trial
                    .rebase(observation, finish_epoch)
                    .map_err(initialization_error)?;
                self.motion_alignment = Some(trial);
                self.discard_imu_through(finish_epoch);
            }
            return Ok(());
        };
        let lla = math::ecef_to_geodetic(state.x_e).ok_or(RuntimeError::InvalidInput)?;
        let q_en = math::ned_to_ecef(lla[0], lla[1]).ok_or(RuntimeError::InvalidInput)?;
        self.install_initial_prior(
            state,
            covariance,
            finish_epoch,
            Anchor {
                position: state.x_e,
                q_en,
                lla: [lla[0].to_degrees(), lla[1].to_degrees(), lla[2]],
            },
        )
    }

    fn discard_imu_through(&mut self, epoch: f64) {
        while self.imu_len > 0 {
            let index = self.imu_head;
            let Some(mut entry) = self.imu[index] else {
                break;
            };
            if entry.interval.end_s <= epoch {
                self.imu[index] = None;
                self.imu_head = (index + 1) % IMU_CAPACITY;
                self.imu_len -= 1;
            } else {
                entry.interval.start_s = entry.interval.start_s.max(epoch);
                self.imu[index] = Some(entry);
                break;
            }
        }
    }

    fn install_initial_prior(
        &mut self,
        state: NominalState,
        prior: Udu<21>,
        epoch: f64,
        anchor: Anchor,
    ) -> Result<(), RuntimeError> {
        self.filter = Some(NavigationFilter::new(
            self.config.filter,
            state,
            prior,
            epoch,
        )?);
        self.anchor = Some(anchor);
        self.initial_epoch_s = epoch;
        self.last_accepted_gnss_s = Some(epoch);
        self.motion_alignment = None;
        self.discard_imu_through(epoch);
        Ok(())
    }

    fn try_initialize(&mut self, gnss: GnssSample) -> Result<(), RuntimeError> {
        if self.latest_imu.is_none() {
            return Ok(());
        }
        let i = self.config.initialization;
        if matches!(i.mount_mode, MountMode::Auto)
            || gnss.heading_rad.or(i.heading_prior_rad).is_none()
        {
            self.try_motion_alignment(gnss)
        } else {
            self.try_manual_alignment(gnss)
        }
    }

    // The manual and motion initializers are mutually exclusive. Keep this
    // matrix workspace out of the automatic initializer's active stack.
    #[inline(never)]
    fn try_manual_alignment(&mut self, gnss: GnssSample) -> Result<(), RuntimeError> {
        let Some(imu) = self.latest_imu else {
            return Ok(());
        };
        let i = self.config.initialization;
        if !stationary_gnss(gnss, i.max_stationary_speed_mps) {
            return Ok(());
        }
        let Some(heading) = gnss.heading_rad.or(i.heading_prior_rad) else {
            return Ok(());
        };
        let epoch = gnss.t_s - f64::from(i.delay_s);
        if epoch > imu.t_s + f64::from(self.config.filter.max_interval_s) {
            return Ok(());
        }
        if epoch < imu.t_s {
            let first = self.imu[self.imu_head];
            if first.is_none_or(|entry| entry.interval.start_s > epoch) {
                return Ok(());
            }
        }
        let startup_imu = (0..self.imu_len)
            .rev()
            .filter_map(|offset| self.imu[(self.imu_head + offset) % IMU_CAPACITY])
            .find(|entry| entry.interval.end_s <= epoch);
        let Some(startup_imu) = startup_imu else {
            return Ok(());
        };
        // Select by physical epoch, not packet arrival: delayed fixes can need
        // an older completed window. The selected window, lever-rate aperture,
        // and subsequent propagation never reuse a physical input sample.
        let gravity = (0..self.gravity_len)
            .rev()
            .map(|offset| self.gravity[(self.gravity_head + offset) % GRAVITY_CAPACITY])
            .find(|window| window.end_s <= startup_imu.interval.start_s);
        let Some(gravity) = gravity else {
            return Ok(());
        };
        let observation = to_ecef(gnss)?;
        let position = Position::new(observation.position_e);
        let q_en = math::ned_to_ecef(gnss.lat_deg.to_radians(), gnss.lon_deg.to_radians())
            .ok_or(RuntimeError::InvalidInput)?;
        let q_cs = match i.mount_mode {
            MountMode::Auto => Rotation::<Car, Sensor>::identity(),
            MountMode::Manual(q) => Rotation::new(q).ok_or(RuntimeError::InvalidConfiguration)?,
        };
        let q_nc = Rotation::<Ned, Car>::new([
            libm::cosf(heading * 0.5),
            0.,
            0.,
            libm::sinf(heading * 0.5),
        ])
        .ok_or(RuntimeError::InvalidInput)?;
        let mut state = NominalState {
            x_e: position,
            v_e: Vector3::new(observation.velocity_e),
            q_es: q_en.compose(&q_nc).compose(&q_cs),
            b_f: Vector3::new([0.; 3]),
            b_omega: Vector3::new([0.; 3]),
            q_cs,
            delay_s: i.delay_s,
            height_m: i.antenna_height_m,
            rear_distance_m: i.rear_axle_distance_m,
        };
        let prior = Udu::from_diagonal(i.prior_std.map(|s| s * s)).map_err(numeric)?;
        // Independent car-attitude and mounting priors induce sensor/mount
        // cross-covariance because C_es = C_ec C_cs. Gravity then conditions this
        // joint distribution once, including its accelerometer-bias uncertainty.
        let mut transform = identity21();
        let c_ec = state.car_attitude().matrix();
        let c_en = q_en.matrix();
        for r in 0..3 {
            for c in 0..3 {
                for base in [0, 3, 6] {
                    transform[base + r][base + c] = c_en[r][c];
                }
                transform[6 + r][15 + c] = c_ec[r][c];
            }
        }
        let prior = prior.transform(&transform).map_err(numeric)?;
        let white = self.config.filter.noise.imu.intensity();
        let gravity_covariance = core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                white[r][c] / gravity.duration_s
                    + if r == c {
                        i.gravity_residual_std_mps2 * i.gravity_residual_std_mps2
                    } else {
                        0.
                    }
            })
        });
        let covariance = MeasurementCovariance::correlated(gravity_covariance).map_err(numeric)?;
        let (refined, prior) = refine_gravity_prior_with_policy(
            &state,
            &prior,
            GravityObservation {
                mean_specific_force_s: gravity.mean_specific_force,
                covariance,
            },
            self.config.filter.calibration,
        )
        .map_err(|_| RuntimeError::InvalidInput)?;
        state = refined;
        // Initialize the IMU origin from the antenna likelihood, carrying the
        // lever/mount/bias correlations instead of declaring the lever exact.
        let input = startup_imu.interval.input;
        let model = navigation::measurement::gnss(&state, input, &self.config.filter.geometry);
        let projection = observation.velocity_projection.matrix();
        let velocity_dimensions = observation.velocity_projection.dimensions();
        let velocity_projector: [[f32; 3]; 3] = core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                (0..velocity_dimensions)
                    .map(|k| projection[k][r] * projection[k][c])
                    .sum()
            })
        });
        for r in 0..3 {
            state.x_e.components[r] += observation.position_e[r] - model.value[r];
            state.v_e.components[r] += (0..3)
                .map(|k| {
                    velocity_projector[r][k]
                        * (observation.velocity_e[k] - model.value[3 + k] as f32)
                })
                .sum::<f32>();
        }
        let mut map = identity21();
        for r in 0..3 {
            map[r].fill(0.);
            for c in 6..21 {
                map[r][c] = -model.h[r][c];
            }
            for c in 0..21 {
                map[3 + r][c] -= (0..3)
                    .map(|k| velocity_projector[r][k] * model.h[3 + k][c])
                    .sum::<f32>();
            }
        }
        let trajectory =
            navigation::prediction::Prediction::new(&state, input, startup_imu.measured_aperture_s)
                .map_err(|e| RuntimeError::Filter(navigation::FilterError::Model(e)))?;
        let derivative = trajectory
            .dense(0.)
            .map_err(|e| RuntimeError::Filter(navigation::FilterError::Model(e)))?
            .time_derivative;
        let time_derivative: [f32; 6] =
            core::array::from_fn(|r| (0..21).map(|k| model.h[r][k] * derivative[k]).sum());
        for r in 0..3 {
            map[r][18] += time_derivative[r];
            map[3 + r][18] += (0..3)
                .map(|k| velocity_projector[r][k] * time_derivative[3 + k])
                .sum::<f32>();
        }
        let base = prior.square_root();
        let receiver = observation.covariance.factor();
        let imu_noise = self.config.filter.noise.imu.factor();
        let mean_scale = 1. / crate::float::sqrtf(startup_imu.measured_aperture_s);
        let mut factor = [[0.; 33]; 21];
        for r in 0..21 {
            for c in 0..21 {
                factor[r][c] = (0..21).map(|k| map[r][k] * base[k][c]).sum();
            }
        }
        for r in 0..3 {
            for c in 0..6 {
                factor[r][21 + c] = receiver[r][c];
                factor[3 + r][21 + c] = (0..velocity_dimensions)
                    .map(|k| projection[k][r] * receiver[3 + k][c])
                    .sum();
                factor[3 + r][27 + c] = -(0..3)
                    .map(|j| {
                        velocity_projector[r][j]
                            * (0..6)
                                .map(|k| model.d[3 + j][k] * imu_noise[k][c])
                                .sum::<f32>()
                    })
                    .sum::<f32>()
                    * mean_scale;
            }
        }
        let prior = Udu::from_factor_in_place(&mut factor, 33).map_err(numeric)?;
        self.install_initial_prior(
            state,
            prior,
            epoch,
            Anchor {
                position,
                q_en,
                lla: [gnss.lat_deg, gnss.lon_deg, gnss.height_m],
            },
        )
    }

    fn drain(&mut self, watermark: f64) -> Result<(), RuntimeError> {
        if let Some(error) = self.fault {
            return Err(error);
        }
        while self.imu_len > 0 {
            let entry = self.imu[self.imu_head].ok_or(RuntimeError::InvalidInput)?;
            if entry.interval.end_s > watermark {
                break;
            }
            let filter = self
                .filter
                .as_mut()
                .ok_or(RuntimeError::RequiresInitialization)?;
            let delay = f64::from(filter.state().delay_s);
            let mut observation = None;
            if let Some(g) = self.gnss[0] {
                let epoch = g.stamp_s - delay;
                if epoch < entry.interval.start_s {
                    self.pop_gnss();
                    return Err(RuntimeError::ObservationTooLate);
                }
                if epoch <= entry.interval.end_s {
                    if self.gnss_len > 1
                        && self.gnss[1].is_some_and(|g| g.stamp_s - delay <= entry.interval.end_s)
                    {
                        self.remove_gnss(1);
                        return Err(RuntimeError::MultipleFixesInAperture);
                    }
                    observation = Some(g);
                }
            }
            let report = match filter.step_with_aperture(
                entry.interval,
                Observations {
                    gnss: observation,
                    constraints: entry.validity,
                },
                entry.measured_aperture_s,
            ) {
                Ok(report) => report,
                Err(error) => {
                    let error = RuntimeError::Filter(error);
                    self.fault = Some(error);
                    return Err(error);
                }
            };
            if observation.is_some() {
                self.last_gnss_rejection_mask = if report.timing_rejected {
                    GNSS_EVENT_POSITION_REJECTED | GNSS_EVENT_VELOCITY_REJECTED
                } else {
                    u32::from(report.diagnostics.rejected_mask())
                        & (GNSS_EVENT_POSITION_REJECTED | GNSS_EVENT_VELOCITY_REJECTED)
                };
            }
            if observation.is_some()
                && !report.timing_rejected
                && report.diagnostics.blocks[..2].iter().any(|b| b.accepted)
            {
                self.last_accepted_gnss_s = observation.map(|g| g.stamp_s - delay);
            }
            if report.diagnostics.blocks[3].accepted {
                let rate = filter
                    .state()
                    .q_cs
                    .rotate(Vector3::new(entry.interval.input.angular_rate))
                    .components[2]
                    .abs();
                self.turn_angle_rad +=
                    rate * (entry.interval.end_s - entry.interval.start_s) as f32;
            }
            self.distance_m += norm(filter.state().v_e.components)
                * (entry.interval.end_s - entry.interval.start_s) as f32;
            if filter.phase() == Phase::CoarseAlignment
                && self.turn_angle_rad >= self.config.initialization.minimum_turn_angle_rad
            {
                let variance = filter.covariance().variances();
                if max_sigma(&variance[15..17]) <= self.config.initialization.coarse_tilt_sigma_rad
                {
                    filter.set_phase(Phase::Navigation);
                }
            }
            self.report = Some(report);
            if observation.is_some() {
                self.pop_gnss();
            }
            self.imu[self.imu_head] = None;
            self.imu_head = (self.imu_head + 1) % IMU_CAPACITY;
            self.imu_len -= 1;
        }
        Ok(())
    }
    fn pop_gnss(&mut self) {
        self.remove_gnss(0);
    }
    fn remove_gnss(&mut self, index: usize) {
        for i in index + 1..self.gnss_len {
            self.gnss[i - 1] = self.gnss[i];
        }
        if self.gnss_len > 0 {
            self.gnss_len -= 1;
            self.gnss[self.gnss_len] = None;
        }
    }
}

/// Consistency of two disjoint physical gyro means under stationary motion.
///
/// White-noise mean differences have covariance Qw (1/T0 + 1/T1). For
/// Brownian gyro correction, integrating both window means gives the exact
/// kernel center_spacing - (T0 + T1)/6. The completed windows share no raw
/// apertures. A passing test does not identify zero body rate: a constant rate
/// or a sufficiently gradual change remains confounded with gyro correction.
fn stationary_gyro_compatible(
    previous: GravityWindow,
    next: GravityWindow,
    config: &Config,
) -> bool {
    let mean_scale = crate::float::sqrtf(1. / previous.duration_s + 1. / next.duration_s);
    let center_spacing =
        (next.end_s - previous.end_s) as f32 + 0.5 * (previous.duration_s - next.duration_s);
    let bias_span = center_spacing - (previous.duration_s + next.duration_s) / 6.;
    if !bias_span.is_finite() || bias_span < 0. {
        return false;
    }
    let bias_scale = crate::float::sqrtf(bias_span);
    let imu = config.filter.noise.imu.factor();
    let bias_clock = config.filter.noise.bias_clock.factor();
    let mut rows = [[0.; 13]; 3];
    for axis in 0..3 {
        for source in 0..6 {
            rows[axis][source] = imu[axis + 3][source] * mean_scale;
        }
        for source in 0..7 {
            rows[axis][source + 6] = bias_clock[axis + 3][source] * bias_scale;
        }
    }
    let Ok(covariance) = Udu::from_factor_in_place(&mut rows, 13) else {
        return false;
    };
    let mut whitened = math::sub(next.mean_angular_rate, previous.mean_angular_rate);
    let mut distance = 0.;
    for axis in (0..3).rev() {
        for later in axis + 1..3 {
            whitened[axis] -= covariance.upper()[axis][later] * whitened[later];
        }
        let variance = covariance.pivots()[axis];
        if variance == 0. {
            // Deliberately exact input directions admit only an exact match;
            // no variance floor is introduced to make a gate invertible.
            if whitened[axis] != 0. {
                return false;
            }
        } else {
            distance += whitened[axis] * whitened[axis] / variance;
        }
    }
    distance.is_finite() && distance <= config.initialization.stationary_gyro_change_gate
}

fn stationary_gnss(sample: GnssSample, limit: f32) -> bool {
    let speed = if sample.velocity_mode == VelocityMode::ThreeDimensional {
        norm(sample.vel_ned_mps)
    } else {
        crate::float::sqrtf(
            sample.vel_ned_mps[0] * sample.vel_ned_mps[0]
                + sample.vel_ned_mps[1] * sample.vel_ned_mps[1],
        )
    };
    speed.is_finite() && speed <= limit
}
fn norm(v: [f32; 3]) -> f32 {
    crate::float::sqrtf(v.iter().map(|x| x * x).sum())
}
fn max_sigma(v: &[f32]) -> f32 {
    crate::float::sqrtf(v.iter().copied().fold(0., f32::max))
}
fn identity21() -> [[f32; 21]; 21] {
    core::array::from_fn(|r| core::array::from_fn(|c| if r == c { 1. } else { 0. }))
}
fn numeric(e: navigation::covariance::NumericalError) -> RuntimeError {
    RuntimeError::Filter(navigation::FilterError::Numerical(e))
}
fn initialization_error(e: navigation::initialization::InitializationError) -> RuntimeError {
    use navigation::initialization::InitializationError;
    match e {
        InitializationError::Model(error) => {
            RuntimeError::Filter(navigation::FilterError::Model(error))
        }
        InitializationError::Numerical(error) => numeric(error),
        InitializationError::InvalidObservation => RuntimeError::InvalidInput,
    }
}
fn to_ecef(g: GnssSample) -> Result<GnssObservation, RuntimeError> {
    let dimensions = match g.velocity_mode {
        VelocityMode::ThreeDimensional => 3,
        VelocityMode::Horizontal => 2,
        VelocityMode::Unavailable => 0,
    };
    if !g.t_s.is_finite()
        || !g.vel_ned_mps[..dimensions].iter().all(|x| x.is_finite())
        || g.pos_std_m.iter().any(|x| !x.is_finite() || *x <= 0.)
        || g.heading_rad.is_some_and(|x| !x.is_finite())
    {
        return Err(RuntimeError::InvalidInput);
    }
    let p = math::geodetic_to_ecef(g.lat_deg.to_radians(), g.lon_deg.to_radians(), g.height_m)
        .ok_or(RuntimeError::InvalidInput)?;
    let q_en = math::ned_to_ecef(g.lat_deg.to_radians(), g.lon_deg.to_radians())
        .ok_or(RuntimeError::InvalidInput)?;
    let c = q_en.matrix();
    let mut factor = [[0.; 6]; 6];
    for r in 0..3 {
        for k in 0..3 {
            factor[r][k] = c[r][k] * g.pos_std_m[k];
        }
    }
    let mut velocity_ned = [0.; 3];
    if dimensions > 0 {
        velocity_ned[..dimensions].copy_from_slice(&g.vel_ned_mps[..dimensions]);
        let covariance: [[f32; 3]; 3] = if let Some(covariance) = g.velocity_covariance_ned {
            // Unobserved dimensions have no likelihood. Their absent variance
            // or cross-covariance must not invalidate the selected submatrix.
            core::array::from_fn(|r| {
                core::array::from_fn(|k| {
                    if r < dimensions && k < dimensions {
                        covariance[r][k]
                    } else {
                        0.
                    }
                })
            })
        } else {
            if g.vel_std_mps[..dimensions]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.)
            {
                return Err(RuntimeError::InvalidInput);
            }
            core::array::from_fn(|r| {
                core::array::from_fn(|k| {
                    if r == k && r < dimensions {
                        g.vel_std_mps[r] * g.vel_std_mps[r]
                    } else {
                        0.
                    }
                })
            })
        };
        let velocity_factor = Udu::from_covariance(&covariance)
            .map_err(numeric)?
            .square_root();
        for r in 0..dimensions {
            for k in 0..3 {
                factor[3 + r][3 + k] = if dimensions == 3 {
                    (0..3).map(|j| c[r][j] * velocity_factor[j][k]).sum()
                } else {
                    velocity_factor[r][k]
                };
            }
        }
    }
    let velocity_projection = match g.velocity_mode {
        VelocityMode::ThreeDimensional => navigation::VelocityProjection::Ecef,
        VelocityMode::Horizontal => navigation::VelocityProjection::HorizontalNed(q_en.inverse()),
        VelocityMode::Unavailable => navigation::VelocityProjection::Unavailable,
    };
    Ok(GnssObservation {
        stamp_s: g.t_s,
        position_e: p.components,
        velocity_e: q_en.rotate(Vector3::new(velocity_ned)).components,
        velocity_projection,
        covariance: MeasurementCovariance::from_factor(factor).map_err(numeric)?,
    })
}

#[cfg(test)]
mod turn_qualification_tests {
    use super::*;

    #[test]
    fn full_buffer_retry_counts_turn_aperture_once() {
        let mut config = Config::default();
        config.timing.buffer_latency_s = 1.;
        config.constraints.rear_axle = false;
        let state = NominalState {
            x_e: Position::new([6_378_137., 0., 0.]),
            v_e: Vector3::new([0.; 3]),
            q_es: Rotation::identity(),
            b_f: Vector3::new([0.; 3]),
            b_omega: Vector3::new([0.; 3]),
            q_cs: Rotation::identity(),
            delay_s: 0.,
            height_m: 0.,
            rear_distance_m: 0.,
        };
        let mut fusion =
            SensorFusion::from_prior(config, state, Udu::from_diagonal([0.01; 21]).unwrap(), 0.)
                .unwrap();
        let sample = |step: usize| ImuSample {
            t_s: step as f64 * 0.01,
            gyro_radps: [0., 0., 0.1],
            accel_mps2: [9.80665, 0., 0.],
        };
        for step in 0..=IMU_CAPACITY {
            assert_eq!(fusion.process_imu(sample(step)).error, None);
        }
        assert_eq!(fusion.imu_len, IMU_CAPACITY);
        let before = fusion.turn_qualification;
        let epoch = fusion.latest_imu.unwrap().t_s;
        let next = sample(IMU_CAPACITY + 1);
        for _ in 0..2 {
            assert_eq!(
                fusion.process_imu(next).error,
                Some(RuntimeError::BufferFull)
            );
            assert_eq!(fusion.latest_imu.unwrap().t_s, epoch);
            assert_eq!(fusion.turn_qualification.integral, before.integral);
            assert_eq!(fusion.turn_qualification.duration_s, before.duration_s);
            assert_eq!(fusion.turn_qualification.qualified, before.qualified);
        }

        // Release one queued aperture, then retry the same physical sample.
        fusion.drain(0.01).unwrap();
        assert_eq!(fusion.imu_len, IMU_CAPACITY - 1);
        assert_eq!(fusion.process_imu(next).error, None);
        assert_eq!(fusion.latest_imu.unwrap().t_s, next.t_s);
        let duration = (next.t_s - epoch) as f32;
        assert_eq!(
            fusion.turn_qualification.duration_s,
            before.duration_s + duration
        );
        assert_eq!(
            fusion.turn_qualification.integral,
            core::array::from_fn(|axis| before.integral[axis] + next.gyro_radps[axis] * duration)
        );
    }
}

#[cfg(test)]
mod stationary_gyro_tests {
    use super::*;
    use crate::navigation::SpectralDensity;

    fn window(end_s: f64, rate: [f32; 3]) -> GravityWindow {
        GravityWindow {
            mean_specific_force: [0., 0., -9.80665],
            mean_angular_rate: rate,
            duration_s: 1.,
            end_s,
        }
    }

    #[test]
    fn quiet_gate_retains_correlated_axes_and_exact_directions() {
        let mut config = Config::default();
        let mut intensity = [[0.; 6]; 6];
        for axis in 0..3 {
            intensity[axis + 3][axis + 3] = 1e-7;
        }
        intensity[3][4] = 0.99e-7;
        intensity[4][3] = 0.99e-7;
        config.filter.noise.imu = SpectralDensity::correlated(intensity).unwrap();
        config.filter.noise.bias_clock = SpectralDensity::diagonal([0.; 7]).unwrap();
        let previous = window(1., [0.; 3]);
        // A diagonal-only gate rejects the common direction and accepts the
        // small difference direction: both decisions would be incorrect.
        assert!(stationary_gyro_compatible(
            previous,
            window(2., [0.0017, 0.0017, 0.]),
            &config,
        ));
        assert!(!stationary_gyro_compatible(
            previous,
            window(2., [0.0003, -0.0003, 0.]),
            &config,
        ));

        config.filter.noise.imu = SpectralDensity::diagonal([0.; 6]).unwrap();
        assert!(stationary_gyro_compatible(
            previous,
            window(2., [0.; 3]),
            &config
        ));
        assert!(!stationary_gyro_compatible(
            previous,
            window(2., [1e-12, 0., 0.]),
            &config,
        ));
    }

    #[test]
    fn quiet_gate_integrates_bias_drift_over_disjoint_unequal_means() {
        let mut config = Config::default();
        config.filter.noise.imu = SpectralDensity::diagonal([0.; 6]).unwrap();
        config.filter.noise.bias_clock =
            SpectralDensity::diagonal([0., 0., 0., 1., 1., 1., 0.]).unwrap();
        let previous = GravityWindow {
            duration_s: 2.,
            ..window(2., [0.; 3])
        };
        // Integrating the Brownian covariance min(s,t) over both means
        // distinguishes their uncertainty from two point observations.
        let next = GravityWindow {
            duration_s: 2.,
            ..window(5., [1., 0., 0.])
        };
        // Equal two-second means separated by one second: 3 - 4/6 = 7/3.
        config.initialization.stationary_gyro_change_gate = 0.42;
        assert!(!stationary_gyro_compatible(previous, next, &config));
        config.initialization.stationary_gyro_change_gate = 0.44;
        assert!(stationary_gyro_compatible(previous, next, &config));
        let unequal = GravityWindow {
            duration_s: 1.,
            ..window(4., [1., 0., 0.])
        };
        // Unequal means [0,2] and [3,4]: center spacing 2.5 minus 3/6 = 2.
        config.initialization.stationary_gyro_change_gate = 0.49;
        assert!(!stationary_gyro_compatible(previous, unequal, &config));
        config.initialization.stationary_gyro_change_gate = 0.51;
        assert!(stationary_gyro_compatible(previous, unequal, &config));
    }

    #[test]
    fn incompatible_quiet_gyro_preserves_pending_alignment_at_different_sample_rates() {
        for samples in [64, 256] {
            let mut fusion = SensorFusion::new();
            let previous = window(120., [-0.0010426382, -0.010574156, 0.00568668]);
            let receiver = GnssSample {
                t_s: previous.end_s,
                lat_deg: 43.,
                lon_deg: -79.,
                height_m: 100.,
                vel_ned_mps: [0.; 3],
                velocity_mode: VelocityMode::ThreeDimensional,
                pos_std_m: [1.; 3],
                vel_std_mps: [0.1; 3],
                velocity_covariance_ned: None,
                heading_rad: None,
            };
            fusion.latest_gnss = Some(receiver);
            fusion.stationary_gyro_reference = Some(previous);
            fusion.gravity[0] = previous;
            fusion.gravity_len = 1;
            fusion.motion_alignment = Some(
                MotionAlignment::new(
                    to_ecef(receiver).unwrap(),
                    previous.mean_specific_force,
                    previous.mean_angular_rate,
                    previous.duration_s,
                    fusion.config,
                )
                .unwrap(),
            );
            let duration = 1. / samples as f32;
            for second in 0..3 {
                for sample in 1..=samples {
                    fusion.accumulate_gravity(
                        ImuSample {
                            t_s: 120. + f64::from(second) + f64::from(sample) / f64::from(samples),
                            gyro_radps: if second < 2 {
                                // Actual one-second departure mean from the stop/go
                                // recording; all original magnitude gates admit it.
                                [0.002352104, -0.011328406, 0.0050900467]
                            } else {
                                previous.mean_angular_rate
                            },
                            accel_mps2: previous.mean_specific_force,
                        },
                        duration,
                    );
                }
                assert!(fusion.motion_alignment.is_some());
                if second < 2 {
                    assert_eq!(fusion.gravity_len, 0);
                    assert_eq!(fusion.stationary_gyro_reference.unwrap().end_s, 120.);
                } else {
                    assert_eq!(fusion.gravity_len, 1);
                    assert_eq!(fusion.stationary_gyro_reference.unwrap().end_s, 123.);
                }
            }
        }
    }
}
