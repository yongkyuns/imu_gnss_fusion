//! Bounded acquisition-time scheduling and geodetic adapters for navigation.
use crate::diagnostics::*;
use crate::fusion_types::*;
use crate::mount_alignment::{MountAlignment, speed};
use crate::navigation::covariance::Udu;
use crate::navigation::geodetic::{self, Car, Ecef, Ned, Position, Sensor};
use crate::navigation::prediction::ImuInput;
use crate::navigation::{
    self, ConstraintValidity, GnssObservation, ImuInterval, MeasurementCovariance,
    NavigationFilter, NavigationSnapshot, NominalState, Observations, Phase, StepReport,
};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)] // Tests or unified dependencies can also link std.
use stack_algebra::Float as _;
use stack_algebra::robotics::{Point3, Rotation, Vector3};
use stack_algebra::{Factor, Matrix, MatrixWrite, Vector};

const IMU_CAPACITY: usize = 64;
const GNSS_CAPACITY: usize = 8;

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
    integral: Vector3<Sensor>,
    duration_s: f32,
    qualified: bool,
}

#[derive(Debug)]
pub struct SensorFusion {
    config: Config,
    estimator: Option<NavigationFilter>,
    mounting: Option<Rotation<Car, Sensor>>,
    mount_alignment: MountAlignment,
    anchor: Option<Anchor>,
    imu: [Option<BufferedImu>; IMU_CAPACITY],
    imu_head: usize,
    imu_len: usize,
    gnss: [Option<GnssObservation>; GNSS_CAPACITY],
    gnss_len: usize,
    latest_imu: Option<ImuSample>,
    latest_gnss: Option<GnssSample>,
    report: Option<StepReport>,
    fault: Option<RuntimeError>,
    initial_epoch_s: f64,
    last_accepted_gnss_s: Option<f64>,
    // Receiver health persists between fixes, independently of IMU step reports
    // and of whether another block from the same fix was accepted.
    last_gnss_rejection_mask: u32,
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
    pub fn with_mount_q_cs(q_cs: Rotation<Car, Sensor>) -> Result<Self, RuntimeError> {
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
            i.max_gravity_error_mps2,
            i.min_start_speed_mps,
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
            || i.min_start_speed_mps <= i.max_stationary_speed_mps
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
        Ok(Self {
            config,
            estimator: None,
            mounting: match config.initialization.mount_mode {
                MountMode::Auto => None,
                MountMode::Manual(mount) => Some(mount),
            },
            mount_alignment: MountAlignment::default(),
            anchor: None,
            imu: [None; IMU_CAPACITY],
            imu_head: 0,
            imu_len: 0,
            gnss: [None; GNSS_CAPACITY],
            gnss_len: 0,
            latest_imu: None,
            latest_gnss: None,
            report: None,
            fault: None,
            initial_epoch_s: 0.,
            last_accepted_gnss_s: None,
            last_gnss_rejection_mask: 0,
            turn_qualification: TurnQualification::default(),
            distance_m: 0.,
        })
    }

    /// Resume from an already established state and covariance at an exact epoch.
    pub fn from_prior(
        config: Config,
        state: NominalState,
        prior: Udu<21>,
        epoch_s: f64,
    ) -> Result<Self, RuntimeError> {
        let mut out = Self::with_config(config)?;
        let lla = geodetic::ecef_to_geodetic(state.x_e).ok_or(RuntimeError::InvalidInput)?;
        let q_en = geodetic::ned_to_ecef(lla[0], lla[1]).ok_or(RuntimeError::InvalidInput)?;
        out.anchor = Some(Anchor {
            position: state.x_e,
            q_en,
            lla: [lla[0].to_degrees(), lla[1].to_degrees(), lla[2]],
        });
        out.set_filter(NavigationFilter::new(config.filter, state, prior, epoch_s)?);
        Ok(out)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn navigation(&self) -> Option<&NavigationFilter> {
        self.estimator.as_ref()
    }
    /// Complete core state and joint covariance at the same physical epoch.
    /// Returns `None` before initialization. Taking a snapshot does not flush
    /// buffered inputs or alter the core's pending covariance batch.
    pub fn navigation_snapshot(&self) -> Result<Option<NavigationSnapshot>, RuntimeError> {
        self.navigation()
            .map(NavigationFilter::snapshot)
            .transpose()
            .map_err(Into::into)
    }
    pub fn diagnostics(&self) -> Option<StepReport> {
        self.report
    }
    pub fn mount_q_cs(&self) -> Option<Rotation<Car, Sensor>> {
        self.estimator
            .as_ref()
            .map(|filter| filter.state().q_cs)
            .or(self.mounting)
    }

    /// The mounting information available before navigation starts.
    pub fn alignment_readiness(&self) -> AlignmentReadiness {
        AlignmentReadiness {
            tilt_ready: self.mount_ready() || self.mount_alignment.tilt_ready(),
            yaw_ready: self.mount_ready(),
        }
    }

    /// Whether a supplied or qualified coarse mounting is available.
    pub fn mount_ready(&self) -> bool {
        self.mounting.is_some()
    }
    pub fn anchor_lla_debug(&self) -> Option<[f32; 3]> {
        Some(self.anchor?.lla.map(|x| x as f32))
    }
    pub fn position_lla_f64(&self) -> Option<[f64; 3]> {
        let p = geodetic::ecef_to_geodetic(self.estimator.as_ref()?.state().x_e)?;
        Some([p[0].to_degrees(), p[1].to_degrees(), p[2]])
    }
    pub fn position_lla(&self) -> Option<[f32; 3]> {
        Some(self.position_lla_f64()?.map(|x| x as f32))
    }

    pub fn process_imu(&mut self, sample: ImuSample) -> Update {
        self.process_imu_with_observer(sample, |_, _| {})
    }

    /// Advance the estimator and report input or filter errors. Call
    /// [`Self::health`] when publishing status at the caller's cadence.
    pub fn ingest_imu(&mut self, sample: ImuSample) -> Result<(), RuntimeError> {
        self.ingest_imu_with_observer(sample, &mut |_, _| {})
    }

    /// Process one packet and inspect every physical interval it completes.
    /// The observer runs after each commit, including intervals released from
    /// the latency buffer. It is borrowed for this call, never stored. Snapshot
    /// work and history storage remain the caller's choice.
    pub fn process_imu_with_observer(
        &mut self,
        sample: ImuSample,
        mut observer: impl FnMut(&Self, &StepReport),
    ) -> Update {
        let ready = self.mount_ready();
        let started = self.estimator.is_some();
        let result = self.ingest_imu_with_observer(sample, &mut observer);
        self.finish(result.err(), ready, started)
    }

    fn ingest_imu_with_observer(
        &mut self,
        sample: ImuSample,
        observer: &mut impl FnMut(&Self, &StepReport),
    ) -> Result<(), RuntimeError> {
        let previous_epoch = self.latest_imu.map(|previous| previous.t_s);
        let previous_qualification = self.turn_qualification;
        let validity = self.profile_constraints(sample);
        let result = self.accept_imu(sample, validity, observer);
        // Admission can reject a retryable packet before consuming its epoch.
        // A consumed input still contributes to qualification if a later core
        // operation fails; only unconsumed inputs restore the previous window.
        if self.latest_imu.map(|latest| latest.t_s) == previous_epoch {
            self.turn_qualification = previous_qualification;
        }
        result
    }

    /// Per-aperture applicability may come from vehicle/suspension/slip status.
    /// Invalid constraints contribute no rows; a small residual is not proof of validity.
    pub fn process_imu_with_constraints(
        &mut self,
        sample: ImuSample,
        validity: ConstraintValidity,
    ) -> Update {
        self.process_imu_with_constraints_and_observer(sample, validity, |_, _| {})
    }

    /// Explicit applicability with the same per-interval observer as
    /// [`Self::process_imu_with_observer`]. No callback is made for rejected
    /// packets, failed core steps, or initialization samples without a step.
    pub fn process_imu_with_constraints_and_observer(
        &mut self,
        sample: ImuSample,
        validity: ConstraintValidity,
        mut observer: impl FnMut(&Self, &StepReport),
    ) -> Update {
        let ready = self.mount_ready();
        let started = self.estimator.is_some();
        let result = self.accept_imu(sample, validity, &mut observer);
        self.finish(result.err(), ready, started)
    }
    pub fn process_gnss(&mut self, sample: GnssSample) -> Update {
        let ready = self.mount_ready();
        let started = self.estimator.as_ref().is_some();
        let result = self.accept_gnss(sample);
        self.finish(result.err(), ready, started)
    }

    /// Flushes buffered physical apertures after the input stream has ended.
    /// No fictitious stationary measurements or covariance resets are added.
    pub fn end_trip(&mut self) -> Update {
        self.end_trip_with_observer(|_, _| {})
    }

    /// Inspect every remaining committed interval while draining the stream.
    pub fn end_trip_with_observer(
        &mut self,
        mut observer: impl FnMut(&Self, &StepReport),
    ) -> Update {
        let ready = self.mount_ready();
        let started = self.estimator.is_some();
        let error = self.drain(f64::INFINITY, &mut observer).err();
        self.finish(error, ready, started)
    }

    /// Nominal output without covariance work. The filter never reanchors ECEF.
    pub fn motion(&self) -> Option<NavigationMotion> {
        let filter = self.estimator.as_ref()?;
        let state = filter.state();
        let anchor = self.anchor?;
        let q_ne = anchor.q_en.inverse();
        let delta = Vector3::<Ecef>::from_vector(
            (state.x_e.as_vector() - anchor.position.as_vector()).cast::<f32>(),
        );
        let position = q_ne * delta;
        let q_nc = q_ne * state.car_attitude();
        Some(NavigationMotion {
            epoch_s: filter.epoch_s(),
            position_ned_m: Point3::new(position.x, position.y, position.z),
            velocity_n: q_ne * state.v_e,
            q_nc,
            mount_q_cs: state.q_cs,
            accelerometer_correction: state.b_f,
            gyro_correction: state.b_omega,
        })
    }

    /// Nominal output with the complete display covariance, on demand.
    ///
    /// Position, velocity and derived car attitude use sparse physical block
    /// maps. Shared algebra forms the symmetric Gram matrix without an unused
    /// intermediate UDU refactorization.
    pub fn solution(&self) -> Option<NavigationSolution> {
        let motion = self.motion()?;
        let filter = self.estimator.as_ref()?;
        let c_ne = self.anchor?.q_en.inverse().matrix();
        let c_nc = motion.q_nc.matrix();
        let mut map = Matrix::<21, 21>::eye();
        map.block_mut_at::<3, 3, 0, 0>().copy_from(&c_ne);
        map.block_mut_at::<3, 3, 3, 3>().copy_from(&c_ne);
        map.block_mut_at::<3, 3, 6, 6>().copy_from(&c_ne);
        map.block_mut_at::<3, 3, 6, 15>().copy_from(&(-c_nc));
        let covariance = filter.current_covariance().ok()?.transform(&map).ok()?;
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
        let Some(filter) = self.estimator.as_ref() else {
            return FusionHealth {
                state: if self.latest_imu.is_some() {
                    FusionState::Initializing
                } else {
                    FusionState::NotReady
                },
                reason_mask: FUSION_HEALTH_REASON_NOT_INITIALIZED
                    | if self.mount_ready() {
                        0
                    } else {
                        FUSION_HEALTH_REASON_MOUNT_NOT_READY
                    },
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
            let c_nc = (q_ne * filter.state().car_attitude()).matrix();
            filter
                .covariance()
                .car_attitude_variances(&c_ne, &-c_nc)
                .ok()
        });
        let attitude_sigma = attitude_variance.map_or(f32::INFINITY, |v| max_sigma(v.as_slice()));
        let mount_sigma = max_sigma(&variance.as_slice()[15..18]);
        let processing_numeric_failure = matches!(
            self.fault,
            Some(RuntimeError::Filter(
                navigation::FilterError::Model(_) | navigation::FilterError::Numerical(_)
            ))
        );
        let numeric_bad = processing_numeric_failure
            || attitude_variance.is_none()
            || !variance.iter().all(|x| x.is_finite() && *x >= 0.);
        let uncertain = max_sigma(&variance.as_slice()[0..3]) > limits.position_sigma_m
            || max_sigma(&variance.as_slice()[3..6]) > limits.velocity_sigma_mps
            || attitude_sigma > limits.attitude_sigma_rad;
        let stale = self
            .last_accepted_gnss_s
            .is_none_or(|t| filter.epoch_s() - t > f64::from(limits.gnss_stale_s));
        let gnss_rejecting = self.last_gnss_rejection_mask != 0;
        let stopped = self.fault.is_some();
        let mut reasons = 0;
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
        &self,
        error: Option<RuntimeError>,
        was_ready: bool,
        was_initialized: bool,
    ) -> Update {
        let health = self.health();
        let event = self.report.map_or(0, |r| {
            u32::from(r.diagnostics.rejected_mask() & 3) | if r.timing_rejected { 3 } else { 0 }
        });
        Update {
            state: health.state,
            mount_ready: self.mount_ready(),
            mount_ready_changed: was_ready != self.mount_ready(),
            navigation_usable: health.navigation_usable,
            navigation_started: !was_initialized && self.estimator.as_ref().is_some(),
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
        let rate = self.estimator.as_ref().map_or(0., |f| {
            let state = f.state();
            let corrected = sample.gyro_radps + state.b_omega;
            let earth_s = state.q_es.inverse() * geodetic::EARTH_RATE;
            (state.q_cs * (corrected - earth_s)).z.abs()
        });
        if let (Some(filter), Some(previous)) = (self.estimator.as_ref(), self.latest_imu) {
            let duration = (sample.t_s - previous.t_s) as f32;
            if self.fault.is_none()
                && duration > 0.
                && duration <= self.config.filter.max_interval_s
                && sample.gyro_radps.is_finite()
                && sample.accel_mps2.is_finite()
            {
                self.turn_qualification.integral += sample.gyro_radps * duration;
                self.turn_qualification.duration_s += duration;
                let window = self.turn_qualification;
                if window.duration_s >= policy.turn_qualification_s {
                    let input = ImuInput {
                        specific_force: Vector3::new(0., 0., 0.),
                        angular_rate: window.integral / window.duration_s,
                    };
                    let model =
                        navigation::measurement::gyro_turn::axial_rate(filter.state(), input);
                    let state_variance = filter
                        .covariance()
                        .projected_variances(&model.h)
                        .map_or(f32::INFINITY, |v| *v.at::<0, 0>());
                    let noise = self.config.filter.noise.imu.factor();
                    let mean_variance = (model.d * noise).squared_norm() / window.duration_s;
                    // The current state can share noise with the completed
                    // window. The sum of standard deviations bounds their
                    // combined uncertainty without assuming independence.
                    let lower_rate = (*model.value.at::<0, 0>() as f32).abs()
                        - policy.turn_confidence_sigma
                            * (state_variance.sqrt() + mean_variance.sqrt());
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
        observer: &mut impl FnMut(&Self, &StepReport),
    ) -> Result<(), RuntimeError> {
        if !sample.t_s.is_finite()
            || !sample.gyro_radps.is_finite()
            || !sample.accel_mps2.is_finite()
        {
            return Err(RuntimeError::InvalidInput);
        }
        if let Some(error) = self.fault {
            return Err(error);
        }
        if self.latest_imu.is_some_and(|p| sample.t_s <= p.t_s) {
            return Err(RuntimeError::NonMonotonicInput);
        }
        if self.estimator.as_ref().is_some() && self.imu_len == IMU_CAPACITY {
            return Err(RuntimeError::BufferFull);
        }
        let previous = self.latest_imu;
        let filter_epoch = self.estimator.as_ref().map(NavigationFilter::epoch_s);
        let previous_epoch = previous.map(|imu| imu.t_s).or(filter_epoch);
        let duration = previous_epoch.map(|epoch| (sample.t_s - epoch) as f32);
        if duration.is_some_and(|dt| dt > self.config.filter.max_interval_s) {
            if filter_epoch.is_some() {
                // The next interval cannot span missing physical inputs.
                self.fault = Some(RuntimeError::ImuGap);
                return Err(RuntimeError::ImuGap);
            }
            self.imu = [None; IMU_CAPACITY];
            self.imu_head = 0;
            self.imu_len = 0;
            self.mount_alignment = MountAlignment::default();
        } else if let Some(previous_epoch) = previous_epoch {
            let start = previous_epoch.max(filter_epoch.unwrap_or(previous_epoch));
            if sample.t_s > start {
                if self.imu_len == IMU_CAPACITY {
                    // Startup history is bounded. Treat lost history as a new
                    // coarse alignment attempt if no mount has been obtained.
                    self.pop_imu();
                    self.mount_alignment = MountAlignment::default();
                }
                let index = (self.imu_head + self.imu_len) % IMU_CAPACITY;
                self.imu[index] = Some(BufferedImu {
                    interval: ImuInterval {
                        start_s: start,
                        end_s: sample.t_s,
                        input: ImuInput {
                            specific_force: sample.accel_mps2,
                            angular_rate: sample.gyro_radps,
                        },
                    },
                    measured_aperture_s: (sample.t_s - previous_epoch) as f32,
                    validity,
                });
                self.imu_len += 1;
            }
        }
        self.latest_imu = Some(sample);

        if self.estimator.is_none()
            && let Some(gnss) = self.latest_gnss
        {
            self.try_initialize(gnss)?;
        }
        let watermark = sample.t_s - self.config.timing.buffer_latency_s;
        if self.estimator.is_some() {
            self.drain(watermark, observer)?;
        } else if self.mounting.is_none() {
            self.advance_mount(watermark, false);
        }
        Ok(())
    }

    fn accept_gnss(&mut self, sample: GnssSample) -> Result<(), RuntimeError> {
        let observation = to_ecef(sample)?;
        if let Some(error) = self.fault {
            return Err(error);
        }
        if self.latest_gnss.is_some_and(|g| sample.t_s <= g.t_s) {
            return Err(RuntimeError::NonMonotonicInput);
        }
        if self.estimator.as_ref().is_none() {
            self.latest_gnss = Some(sample);
            return self.try_initialize(sample);
        }
        let filter = self
            .estimator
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

    fn pop_imu(&mut self) {
        self.imu[self.imu_head] = None;
        self.imu_head = (self.imu_head + 1) % IMU_CAPACITY;
        self.imu_len -= 1;
    }

    fn advance_mount(&mut self, watermark: f64, split: bool) {
        while let Some(mut entry) = self.imu[self.imu_head] {
            let end = entry.interval.end_s.min(watermark);
            if end <= entry.interval.start_s || (!split && end < entry.interval.end_s) {
                break;
            }
            let duration = (end - entry.interval.start_s) as f32;
            self.mount_alignment.imu(
                entry.interval.input,
                end,
                duration,
                &self.config.initialization,
            );
            if end < entry.interval.end_s {
                entry.interval.start_s = end;
                self.imu[self.imu_head] = Some(entry);
                break;
            }
            self.pop_imu();
        }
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

    fn set_filter(&mut self, mut filter: NavigationFilter) {
        filter.set_phase(Phase::Navigation);
        self.mounting = Some(filter.state().q_cs);
        self.initial_epoch_s = filter.epoch_s();
        self.estimator = Some(filter);
    }

    fn try_initialize(&mut self, gnss: GnssSample) -> Result<(), RuntimeError> {
        let config = self.config.initialization;
        let epoch = gnss.t_s - f64::from(config.delay_s);
        if self.latest_imu.is_some_and(|imu| imu.t_s < epoch) {
            return Ok(());
        }
        if self.mounting.is_none() {
            if self.latest_imu.is_none() || self.mount_alignment.already_saw(gnss.t_s) {
                return Ok(());
            }
            if self.mount_alignment.imu_end.is_some_and(|end| end > epoch) {
                // The fix arrived beyond the alignment holdback. Take a
                // fresh matched span rather than mixing unmatched epochs.
                return Ok(());
            }
            self.advance_mount(epoch, true);
            self.mounting = self.mount_alignment.fix(gnss, &config);
        }
        let Some(mount) = self.mounting else {
            return Ok(());
        };
        if gnss.velocity_mode == VelocityMode::Unavailable
            || speed(gnss) < config.min_start_speed_mps
        {
            return Ok(());
        }
        if self.latest_imu.is_some_and(|imu| imu.t_s > epoch)
            && !self.imu[self.imu_head].is_some_and(|entry| entry.interval.start_s <= epoch)
        {
            // Every interval after the seed must still be available.
            return Ok(());
        }
        self.start_from_fix(gnss, mount, epoch)
    }

    #[inline(never)]
    fn start_from_fix(
        &mut self,
        gnss: GnssSample,
        mount: Rotation<Car, Sensor>,
        epoch: f64,
    ) -> Result<(), RuntimeError> {
        let config = self.config.initialization;
        let lat = gnss.lat_deg.to_radians();
        let lon = gnss.lon_deg.to_radians();
        let position = geodetic::geodetic_to_ecef(lat, lon, gnss.height_m)
            .ok_or(RuntimeError::InvalidInput)?;
        let q_en = geodetic::ned_to_ecef(lat, lon).ok_or(RuntimeError::InvalidInput)?;
        let mut velocity = gnss.vel_ned_mps;
        if gnss.velocity_mode == VelocityMode::Horizontal {
            velocity.z = 0.;
        }
        let heading = gnss.heading_rad.unwrap_or_else(|| {
            let course = velocity.y.atan2(velocity.x);
            match config.initial_travel_direction {
                InitialTravelDirection::Forward => course,
                InitialTravelDirection::Reverse => course + core::f32::consts::PI,
            }
        });
        let q_nc = Rotation::<Ned, Car>::from_euler_zyx(0., 0., heading)
            .ok_or(RuntimeError::InvalidInput)?;
        let state = NominalState {
            x_e: position,
            v_e: q_en * velocity,
            q_es: q_en * q_nc * mount,
            b_f: Vector3::default(),
            b_omega: Vector3::default(),
            q_cs: mount,
            delay_s: config.delay_s,
            height_m: config.antenna_height_m,
            rear_distance_m: config.rear_axle_distance_m,
        };
        let variances = config.prior_std.map(|std| std * std);
        let filter =
            NavigationFilter::with_diagonal_prior(self.config.filter, state, variances, epoch)?;
        self.set_filter(filter);
        self.anchor = Some(Anchor {
            position,
            q_en,
            lla: [gnss.lat_deg, gnss.lon_deg, gnss.height_m],
        });
        self.last_accepted_gnss_s = Some(epoch);
        self.discard_imu_through(epoch);
        Ok(())
    }

    fn drain(
        &mut self,
        watermark: f64,
        observer: &mut impl FnMut(&Self, &StepReport),
    ) -> Result<(), RuntimeError> {
        if let Some(error) = self.fault {
            return Err(error);
        }
        while self.imu_len > 0 {
            let entry = self.imu[self.imu_head].ok_or(RuntimeError::InvalidInput)?;
            if entry.interval.end_s > watermark {
                break;
            }
            let filter = self
                .estimator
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
            self.distance_m += filter.state().v_e.as_vector().norm()
                * (entry.interval.end_s - entry.interval.start_s) as f32;
            self.report = Some(report);
            if observation.is_some() {
                self.pop_gnss();
            }
            self.imu[self.imu_head] = None;
            self.imu_head = (self.imu_head + 1) % IMU_CAPACITY;
            self.imu_len -= 1;
            observer(self, &report);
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

fn max_sigma(v: &[f32]) -> f32 {
    v.iter().copied().fold(0., f32::max).sqrt()
}
fn numeric(e: navigation::covariance::NumericalError) -> RuntimeError {
    RuntimeError::Filter(navigation::FilterError::Numerical(e))
}
fn to_ecef(g: GnssSample) -> Result<GnssObservation, RuntimeError> {
    let dimensions = match g.velocity_mode {
        VelocityMode::ThreeDimensional => 3,
        VelocityMode::Horizontal => 2,
        VelocityMode::Unavailable => 0,
    };
    if !g.t_s.is_finite()
        || !g.vel_ned_mps.as_vector().as_slice()[..dimensions]
            .iter()
            .all(|x| x.is_finite())
        || g.pos_std_m.iter().any(|x| !x.is_finite() || *x <= 0.)
        || g.heading_rad.is_some_and(|x| !x.is_finite())
    {
        return Err(RuntimeError::InvalidInput);
    }
    let p = geodetic::geodetic_to_ecef(g.lat_deg.to_radians(), g.lon_deg.to_radians(), g.height_m)
        .ok_or(RuntimeError::InvalidInput)?;
    let q_en = geodetic::ned_to_ecef(g.lat_deg.to_radians(), g.lon_deg.to_radians())
        .ok_or(RuntimeError::InvalidInput)?;
    let c = q_en.to_rotation_matrix();
    let mut factor = Factor::<6, 6>::zero();
    let position_factor = *c.as_matrix() * Matrix::from_diagonal(g.pos_std_m.into_array());
    factor
        .block_mut_at::<3, 3, 0, 0>()
        .copy_from(&position_factor);
    let mut velocity_ned = Vector3::<Ned>::new(0., 0., 0.);
    if dimensions > 0 {
        velocity_ned.as_vector_mut().as_mut_slice()[..dimensions]
            .copy_from_slice(&g.vel_ned_mps.as_vector().as_slice()[..dimensions]);
        let covariance = if let Some(covariance) = g.velocity_covariance_ned {
            // Unobserved dimensions have no likelihood. Their absent variance
            // or cross-covariance must not invalidate the selected submatrix.
            Matrix::from_fn(|r, k| {
                if r < dimensions && k < dimensions {
                    covariance[(r, k)]
                } else {
                    0.
                }
            })
        } else {
            if g.vel_std_mps.as_slice()[..dimensions]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.)
            {
                return Err(RuntimeError::InvalidInput);
            }
            let variances = Vector::<3>::from_fn(|r, _| {
                if r < dimensions {
                    g.vel_std_mps[r] * g.vel_std_mps[r]
                } else {
                    0.
                }
            });
            Matrix::from_diagonal(variances.into_array())
        };
        let velocity_factor = Udu::from_covariance(&covariance)
            .map_err(numeric)?
            .square_root();
        let velocity_factor = if dimensions == 3 {
            *c.as_matrix() * velocity_factor
        } else {
            velocity_factor
        };
        factor
            .block_mut_at::<3, 3, 3, 3>()
            .copy_from(&velocity_factor);
    }
    let velocity_projection = match g.velocity_mode {
        VelocityMode::ThreeDimensional => navigation::VelocityProjection::Ecef,
        VelocityMode::Horizontal => navigation::VelocityProjection::HorizontalNed(q_en.inverse()),
        VelocityMode::Unavailable => navigation::VelocityProjection::Unavailable,
    };
    Ok(GnssObservation {
        stamp_s: g.t_s,
        position_e: p,
        velocity_e: c * velocity_ned,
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
            x_e: Position::new(6_378_137., 0., 0.),
            v_e: Vector3::new(0., 0., 0.),
            q_es: Rotation::identity(),
            b_f: Vector3::new(0., 0., 0.),
            b_omega: Vector3::new(0., 0., 0.),
            q_cs: Rotation::identity(),
            delay_s: 0.,
            height_m: 0.,
            rear_distance_m: 0.,
        };
        let mut fusion = SensorFusion::from_prior(
            config,
            state,
            Udu::from_diagonal(Vector::from_array([0.01; 21])).unwrap(),
            0.,
        )
        .unwrap();
        let sample = |step: usize| ImuSample {
            t_s: step as f64 * 0.01,
            gyro_radps: Vector3::new(0., 0., 0.1),
            accel_mps2: Vector3::new(9.80665, 0., 0.),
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
        fusion.drain(0.01, &mut |_, _| {}).unwrap();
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
            before.integral + next.gyro_radps * duration
        );
    }
}
