//! Bounded acquisition-time scheduling and geodetic adapters for navigation.
use crate::diagnostics::*;
use crate::fusion_types::*;
use crate::navigation::covariance::Udu;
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
    gravity_duration_s: f32,
    gravity: [GravityWindow; GRAVITY_CAPACITY],
    gravity_head: usize,
    gravity_len: usize,
    report: Option<StepReport>,
    fault: Option<RuntimeError>,
    initial_epoch_s: f64,
    last_accepted_gnss_s: Option<f64>,
    turn_angle_rad: f32,
    distance_m: f32,
}

impl Default for SensorFusion {
    fn default() -> Self {
        Self::new()
    }
}
impl SensorFusion {
    /// Illustrative profile. A production system supplies a characterized Config.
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
            i.max_gravity_error_mps2,
            i.coarse_tilt_sigma_rad,
            i.minimum_turn_angle_rad,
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
            gravity_duration_s: 0.,
            gravity: [GravityWindow::default(); GRAVITY_CAPACITY],
            gravity_head: 0,
            gravity_len: 0,
            report: None,
            fault: None,
            initial_epoch_s: 0.,
            last_accepted_gnss_s: None,
            turn_angle_rad: 0.,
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
        let validity = self.profile_constraints(sample);
        self.process_imu_with_constraints(sample, validity)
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

    /// A display-only transformation. The filter itself never reanchors ECEF.
    pub fn solution(&self) -> Option<NavigationSolution> {
        let filter = self.filter.as_ref()?;
        let state = filter.state();
        let anchor = self.anchor?;
        let q_ne = anchor.q_en.inverse();
        let c_ne = q_ne.matrix();
        let delta = core::array::from_fn(|k| {
            (state.x_e.components[k] - anchor.position.components[k]) as f32
        });
        let position = math::mat_vec(c_ne, delta);
        let mut j =
            core::array::from_fn(|r| core::array::from_fn(|c| if r == c { 1. } else { 0. }));
        for block in [0, 3, 6] {
            for r in 0..3 {
                for c in 0..3 {
                    j[block + r][block + c] = c_ne[r][c];
                }
            }
        }
        let c_nc = q_ne.compose(&state.car_attitude()).matrix();
        for r in 0..3 {
            for c in 0..3 {
                j[6 + r][15 + c] = -c_nc[r][c];
            }
        }
        let covariance = filter.covariance().transform(&j).ok()?.to_covariance();
        Some(NavigationSolution {
            epoch_s: filter.epoch_s(),
            position_ned_m: position,
            velocity_n: q_ne.rotate(state.v_e).components,
            q_nc: q_ne.compose(&state.car_attitude()).quaternion(),
            mount_q_cs: state.q_cs.quaternion(),
            accelerometer_correction: state.b_f.components,
            gyro_correction: state.b_omega.components,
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
        let stopped = self.fault.is_some();
        let mut reasons = 0;
        if !self.mount_ready() {
            reasons |= FUSION_HEALTH_REASON_MOUNT_NOT_READY;
        }
        if stale {
            reasons |= FUSION_HEALTH_REASON_GNSS_STALE;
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
        } else if !usable {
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
            degraded: !usable || stale,
            navigation_usable: usable,
            reason_mask: reasons,
            metrics: FusionHealthMetrics {
                post_init_time_s: (filter.epoch_s() - self.initial_epoch_s) as f32,
                distance_m: self.distance_m,
                mount_sigma_max_deg: mount_sigma.to_degrees(),
                attitude_sigma_max_deg: attitude_sigma.to_degrees(),
                recent_gnss_issue_count: self.report.map_or(0, |r| {
                    u32::from(r.diagnostics.rejected_mask() & 3 != 0 || r.timing_rejected)
                }),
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

    fn profile_constraints(&self, sample: ImuSample) -> ConstraintValidity {
        let policy = self.config.constraints;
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
        ConstraintValidity {
            rear_axle: policy.rear_axle,
            gyro_turn: policy.gyro_turn && rate >= policy.min_turn_rate_radps,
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
                self.accumulate_gravity(sample, duration);
            }
        }
        self.latest_imu = Some(sample);
        if let Some(previous) = previous {
            // Gravity-window samples are consumed only by the initialization
            // likelihood. Later raw apertures are retained until an exact-epoch
            // prior can be initialized from a receiver fix.
            if self.filter.is_some() || had_gravity {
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
        self.gravity_duration_s = 0.;
        self.gravity_head = 0;
        self.gravity_len = 0;
        self.imu.fill(None);
        self.imu_head = 0;
        self.imu_len = 0;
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
        }
        self.gravity_duration_s += duration;
        if self.gravity_duration_s >= i.gravity_duration_s {
            let window = GravityWindow {
                mean_specific_force: self.gravity_sum.map(|v| v / self.gravity_duration_s),
                duration_s: self.gravity_duration_s,
                end_s: sample.t_s,
            };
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
            self.gravity_duration_s = 0.;
        }
    }

    fn try_initialize(&mut self, gnss: GnssSample) -> Result<(), RuntimeError> {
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
        let mean_scale = 1. / libm::sqrtf(startup_imu.measured_aperture_s);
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
        self.filter = Some(NavigationFilter::new(
            self.config.filter,
            state,
            prior,
            epoch,
        )?);
        self.anchor = Some(Anchor {
            position,
            q_en,
            lla: [gnss.lat_deg, gnss.lon_deg, gnss.height_m],
        });
        self.initial_epoch_s = epoch;
        self.last_accepted_gnss_s = Some(epoch);
        while self.imu_len > 0 {
            let index = self.imu_head;
            let mut entry = self.imu[index].ok_or(RuntimeError::InvalidInput)?;
            if entry.interval.end_s <= epoch {
                self.imu[index] = None;
                self.imu_head = (index + 1) % IMU_CAPACITY;
                self.imu_len -= 1;
            } else {
                entry.interval.start_s = epoch;
                self.imu[index] = Some(entry);
                break;
            }
        }
        Ok(())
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
            let variance = filter.covariance().variances();
            if self.turn_angle_rad >= self.config.initialization.minimum_turn_angle_rad
                && max_sigma(&variance[15..17]) <= self.config.initialization.coarse_tilt_sigma_rad
            {
                filter.set_phase(Phase::Navigation);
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

fn stationary_gnss(sample: GnssSample, limit: f32) -> bool {
    let speed = if sample.velocity_mode == VelocityMode::ThreeDimensional {
        norm(sample.vel_ned_mps)
    } else {
        libm::sqrtf(
            sample.vel_ned_mps[0] * sample.vel_ned_mps[0]
                + sample.vel_ned_mps[1] * sample.vel_ned_mps[1],
        )
    };
    speed.is_finite() && speed <= limit
}
fn norm(v: [f32; 3]) -> f32 {
    libm::sqrtf(v.iter().map(|x| x * x).sum())
}
fn max_sigma(v: &[f32]) -> f32 {
    libm::sqrtf(v.iter().copied().fold(0., f32::max))
}
fn identity21() -> [[f32; 21]; 21] {
    core::array::from_fn(|r| core::array::from_fn(|c| if r == c { 1. } else { 0. }))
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
