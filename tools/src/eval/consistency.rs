//! Reproducible covariance campaigns using the production navigation filter.
//! Truth comes from independent f64 rigid-body kinematics. Each fixed checkpoint
//! has at most one sample per seed; trajectory samples are not independent runs.

use super::consistency_stats::{
    ConsistencyAccumulator, ConsistencySummary, CoverageAssessment, PointwiseNisAccumulator,
    PointwiseNisSummary,
};
use super::gnss_ins::{quat_conj, quat_from_rpy_deg, quat_mul};
use crate::synthetic::gnss_ins_path::{AxisNoise, BiasProcess, sample_bias_history};
use crate::synthetic::rigid_body::{RigidBodySample, quaternion_matrix};
use crate::visualizer::model::{PlotData, Trace};
use anyhow::{Context, Result, anyhow, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::geodetic::Position;
use sensor_fusion::navigation::prediction::ImuInput;
use sensor_fusion::navigation::{
    ConstraintValidity, FilterConfig, GnssObservation, ImuInterval, InnovationGates,
    MeasurementCovariance, NavigationFilter, NavigationSnapshot, NominalState, Observations,
    SpectralDensity, StepReport, VelocityProjection,
};
use serde::Serialize;
use stack_algebra::robotics::Vector3;
use stack_algebra::{Matrix, Quaternion, Vector};
use std::num::NonZeroU16;
use std::path::Path;

#[path = "consistency_attitude.rs"]
mod attitude;
use super::motion_innovations::{GyroInnovationAccumulator, GyroInnovationSummary};
use attitude::CarAttitudeAccumulator;
#[path = "consistency_startup.rs"]
mod startup;
pub use attitude::CarAttitudeSummary;
pub use startup::StartupEvents;

const ANCHOR: [f64; 3] = [0.7609635538695277, -1.3861365585282964, 120.0];
const MOUNT_DEG: [f64; 3] = [5.0, -4.0, 12.0];
const HEIGHT_M: f64 = 1.4;
const REAR_M: f64 = 1.5;
const DELAY_S: f64 = 0.002;
const ACCEL_BIAS: [f64; 3] = [0.02, -0.03, 0.01];
const GYRO_BIAS: [f64; 3] = [0.0005, -0.0003, 0.0002];
const NOMINAL_IMU_WHITE_INTENSITY: [f64; 6] = [1e-4, 1e-4, 1e-4, 1e-7, 1e-7, 1e-7];
pub(crate) const PRIOR_STD: [f64; 21] = [
    1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.003, 0.003, 0.005, 0.02, 0.02, 0.02, 0.0003, 0.0003, 0.0003,
    0.02, 0.02, 0.02, 0.0005, 0.2, 0.3,
];

/// Select only the IMU white-noise family; sensor biases and prior uncertainty
/// remain present. The same selection applies to truth and filter intensity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum ImuWhiteNoiseFamily {
    Both,
    GyroOnly,
    AccelerometerOnly,
}

impl ImuWhiteNoiseFamily {
    fn scales(self, sigma_scale: f64) -> [f64; 6] {
        std::array::from_fn(|i| {
            let active = match self {
                Self::Both => true,
                Self::GyroOnly => i >= 3,
                Self::AccelerometerOnly => i < 3,
            };
            if active { sigma_scale } else { 0.0 }
        })
    }

    fn intensity(self, sigma_scale: f64) -> [f64; 6] {
        let scales = self.scales(sigma_scale);
        std::array::from_fn(|i| NOMINAL_IMU_WHITE_INTENSITY[i] * scales[i] * scales[i])
    }
}

/// Physical and assumed scales multiply white-noise standard deviations.
/// They are independent controls; matching them is the experimenter's choice.
#[derive(Clone, Debug, Serialize)]
pub struct ConsistencyConfig {
    pub runs: usize,
    pub first_seed: u64,
    pub imu_hz: u16,
    pub covariance_stride: u16,
    pub pseudo_stride: u16,
    pub imu_white_noise_family: ImuWhiteNoiseFamily,
    /// Multiplies physical density; `understated_imu` additionally multiplies by two.
    pub physical_imu_noise_scale: f64,
    pub assumed_imu_noise_scale: f64,
    pub assumed_gnss_noise_scale: f64,
    /// Diagnostic receiver selection. False withholds velocity likelihoods;
    /// all six receiver noise components are still generated for paired runs.
    /// The default remains position plus velocity.
    pub use_gnss_velocity: bool,
    /// Physical fix epoch is the half-second boundary minus this phase. None
    /// preserves the historical midpoint of that rate's final IMU aperture.
    pub gnss_phase_s: Option<f64>,
    /// Override each selected scenario's physical duration in whole seconds.
    pub duration_s: Option<u16>,
    /// Multiplies the 0.1 rad roll and 0.15 rad pitch amplitudes in tilted cases.
    pub roll_pitch_amplitude_scale: f64,
    /// A considered height retains its prior uncertainty and cross-covariance.
    pub estimate_antenna_height: bool,
    /// Host experiment only: model a persistent noiseless raw gyro rate jointly
    /// with navigation. Density is the held-rate random walk, in rad^2/s^3.
    /// None retains the production filter and its original stochastic model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub joint_rate_density: Option<f64>,
    /// Host reference with endpoint rate/acceleration and one gyro aperture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_acceleration: Option<RateAccelerationConfig>,
    pub cases: Vec<String>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct RateAccelerationConfig {
    pub jerk_density_rad2_s5: f64,
    /// Numerical mechanization subdivisions, distinct from the sensor aperture.
    pub integration_substeps: u16,
}
impl Default for ConsistencyConfig {
    fn default() -> Self {
        Self {
            runs: 100,
            first_seed: 1,
            imu_hz: 100,
            covariance_stride: 1,
            pseudo_stride: 10,
            imu_white_noise_family: ImuWhiteNoiseFamily::Both,
            physical_imu_noise_scale: 1.0,
            assumed_imu_noise_scale: 1.0,
            assumed_gnss_noise_scale: 1.0,
            use_gnss_velocity: true,
            gnss_phase_s: None,
            duration_s: None,
            roll_pitch_amplitude_scale: 1.0,
            estimate_antenna_height: true,
            joint_rate_density: None,
            rate_acceleration: None,
            cases: vec![
                "stationary".into(),
                "accel_brake".into(),
                "figure_eight".into(),
            ],
        }
    }
}

impl ConsistencyConfig {
    fn physical_imu_scale(&self, scenario: Scenario) -> f64 {
        self.physical_imu_noise_scale
            * if matches!(scenario, Scenario::UnderstatedImu) {
                2.0
            } else {
                1.0
            }
    }

    fn gnss_phase(&self) -> f64 {
        self.gnss_phase_s.unwrap_or(0.5 / f64::from(self.imu_hz))
    }

    fn scenario_duration(&self, scenario: Scenario) -> u16 {
        self.duration_s.unwrap_or_else(|| scenario.duration_s())
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Scenario {
    Propagation,
    Stationary,
    AccelBrake,
    LeftTurn,
    RightTurn,
    FigureEight,
    FigureEightPitchRoll,
    RateTransitions,
    #[serde(rename = "outage_120")]
    Outage120,
    PitchRoll,
    VehicleConstraints,
    GnssColored,
    GnssCorrelated,
    BiasRandomWalk,
    BiasGaussMarkov,
    UnderstatedImu,
    Slip,
    SlipQualified,
    Startup,
}
impl Scenario {
    pub const ALL: [Self; 19] = [
        Self::Propagation,
        Self::Stationary,
        Self::AccelBrake,
        Self::LeftTurn,
        Self::RightTurn,
        Self::FigureEight,
        Self::FigureEightPitchRoll,
        Self::RateTransitions,
        Self::Outage120,
        Self::PitchRoll,
        Self::VehicleConstraints,
        Self::GnssColored,
        Self::GnssCorrelated,
        Self::BiasRandomWalk,
        Self::BiasGaussMarkov,
        Self::UnderstatedImu,
        Self::Slip,
        Self::SlipQualified,
        Self::Startup,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Propagation => "propagation",
            Self::Stationary => "stationary",
            Self::AccelBrake => "accel_brake",
            Self::LeftTurn => "left_turn",
            Self::RightTurn => "right_turn",
            Self::FigureEight => "figure_eight",
            Self::FigureEightPitchRoll => "figure_eight_pitch_roll",
            Self::RateTransitions => "rate_transitions",
            Self::Outage120 => "outage_120",
            Self::PitchRoll => "pitch_roll",
            Self::VehicleConstraints => "vehicle_constraints",
            Self::GnssColored => "gnss_colored",
            Self::GnssCorrelated => "gnss_correlated",
            Self::BiasRandomWalk => "bias_random_walk",
            Self::BiasGaussMarkov => "bias_gauss_markov",
            Self::UnderstatedImu => "understated_imu",
            Self::Slip => "slip",
            Self::SlipQualified => "slip_qualified",
            Self::Startup => "startup",
        }
    }
    fn duration_s(self) -> u16 {
        match self {
            Self::Propagation | Self::Stationary => 30,
            Self::Outage120 => 170,
            Self::Startup => 90,
            Self::RateTransitions => 600,
            _ => 60,
        }
    }
    fn contract(self) -> &'static str {
        match self {
            Self::VehicleConstraints => {
                "Known Gaussian prior; exact planar constraints with positive deployment residual noise. Conservative residual model, not a matched chi-square null."
            }
            Self::Slip => {
                "Deliberate mismatch: body lateral slip while rear-axle constraint remains enabled; production gates active."
            }
            Self::SlipQualified => {
                "Same physical sideslip as slip, with invalid vehicle pseudo observations withheld through ConstraintValidity. This tests a caller-supplied validity decision, not automatic slip detection."
            }
            Self::GnssColored => {
                "Deliberate mismatch: stationary AR(1) receiver errors with 5 s correlation time; reported per-fix covariance is correct, independence assumption is false."
            }
            Self::UnderstatedImu => {
                "The selected physical IMU white-noise family has twice the configured physical sigma scale. Its matched assumed sigma scale is twice physical_imu_noise_scale; default scales deliberately understate it."
            }
            Self::FigureEightPitchRoll => {
                "The planar figure-eight reference translation and yaw are retained, with sustained sinusoidal roll/pitch and complete rigid-body lever kinematics. Known Gaussian prior, constant calibration, independent sensor noise, no vehicle pseudo observations."
            }
            Self::RateTransitions => {
                "Deterministic motion-prior stress: quiet until 120 s, a 30 s smooth ramp into the 3D figure eight, sustained motion until 450 s, a 30 s smooth stop, then quiet until 600 s. The physical time warp transforms translation, angular rate and angular acceleration together. No truth-based estimator mode switch."
            }
            Self::GnssCorrelated => {
                "Known Gaussian prior and white sensor noise; receiver position/velocity errors have 0.6 cross-correlation per ECEF axis, and the complete 6x6 covariance is supplied to the production core."
            }
            Self::BiasRandomWalk => {
                "Known Gaussian prior; sensor bias random walks use the configured driving intensity and exact jointly sampled interval means/endpoints. Constant mount, lengths, and clock."
            }
            Self::BiasGaussMarkov => {
                "Deliberate mismatch: truth sensor biases follow a 20 s Gauss-Markov process; filter uses a random walk with the same diffusion intensity and omits mean reversion."
            }
            Self::Startup => {
                "Public streaming runtime and automatic startup. Initializer prior is not the known-prior ensemble; available-state statistics are conditional on startup."
            }
            _ => {
                "Known Gaussian local prior; independent aperture-mean IMU noise and receiver fixes; no pseudo constraints; constant physical sensor biases and calibration. Nonlinear/discretization effects remain under test."
            }
        }
    }
    fn constraints(self) -> bool {
        matches!(self, Self::VehicleConstraints | Self::Slip)
    }
    fn gnss_visible(self, t: f64) -> bool {
        !(matches!(self, Self::Propagation)
            || matches!(self, Self::Outage120) && (30.0..150.0).contains(&t))
    }
}

#[derive(Debug, Serialize)]
pub struct CampaignReport {
    pub schema_version: u8,
    pub settings: ConsistencyConfig,
    pub known_prior_std: [f64; 21],
    pub truth_mount_rpy_deg: [f64; 3],
    pub truth_initial_accelerometer_bias_sensor: [f64; 3],
    pub truth_initial_gyro_bias_sensor: [f64; 3],
    /// [receiver timestamp offset s, antenna height m, rear distance m].
    pub truth_clock_and_lengths: [f64; 3],
    pub truth_nominal_imu_white_intensity: [f64; 6],
    pub gnss_hz: f64,
    pub conventions: &'static str,
    pub statistical_scope: &'static str,
    pub cases: Vec<CaseReport>,
}
#[derive(Debug, Serialize)]
pub struct CaseReport {
    pub scenario: Scenario,
    pub model_contract: &'static str,
    pub duration_s: u16,
    pub effective_truth_imu_white_intensity: [f64; 6],
    pub effective_assumed_imu_white_intensity: [f64; 6],
    pub effective_gnss_phase_s: f64,
    pub height_excitation: HeightExcitation,
    pub requested_runs: usize,
    pub completed_runs: usize,
    pub failures: Vec<RunFailure>,
    pub timing_rejections: usize,
    pub startup_events: Vec<SeededStartupEvents>,
    /// Known-prior runs only, including incomplete runs with missing endpoints.
    /// Automatic startup has a different initialization population and is omitted.
    pub height_learning: Vec<HeightLearningRecord>,
    /// Corrected physical aperture-mean rate; absent for the production filter.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub joint_rate_checkpoints: Vec<RateCheckpoint>,
    /// Instantaneous corrected inertial rate and its sensor-component derivative.
    /// These endpoint quantities differ from the 24-state aperture-mean record.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rate_acceleration_checkpoints: Vec<RateAccelerationCheckpoint>,
    /// One time-series summary per seed, without treating epochs as replicates.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gyro_innovations: Vec<GyroInnovationSummary>,
    pub checkpoints: Vec<CheckpointReport>,
    pub innovations: [InnovationSummary; 4],
}

/// Noiseless physical excitation sampled at the receiver's acquisition epochs.
/// These are sensitivity indicators, not a full-state observability certificate.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct HeightExcitation {
    pub sampled_epochs: usize,
    pub transverse_angular_rate_rms_radps: f64,
    /// RMS change of C_ec e_z relative to its first sampled direction.
    pub height_axis_change_rms: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct HeightEndpoint {
    pub epoch_s: f64,
    pub error_m: f64,
    pub variance_m2: f64,
}

impl HeightEndpoint {
    fn from_snapshot(snapshot: &NavigationSnapshot) -> Self {
        Self {
            epoch_s: snapshot.epoch_s,
            error_m: HEIGHT_M - f64::from(snapshot.state.height_m),
            variance_m2: f64::from(snapshot.covariance[(19, 19)]),
        }
    }
}

/// Paired endpoints expose actual learning separately from covariance shrinkage.
/// Use seed-matched complete records for paired policy or noise-family contrasts.
#[derive(Clone, Debug, Serialize)]
pub struct HeightLearningRecord {
    pub seed: u64,
    pub completed: bool,
    pub initial: Option<HeightEndpoint>,
    pub final_state: Option<HeightEndpoint>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub checkpoints: Vec<HeightEndpoint>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RateCheckpoint {
    pub seed: u64,
    pub epoch_s: f64,
    pub error_rad_s: [f64; 3],
    pub covariance_rad2_s2: [[f64; 3]; 3],
    /// Full navigation/rate quadratic form; requires positive definite joint
    /// covariance and never adds jitter or drops cross terms.
    pub joint_nees: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RateAccelerationCheckpoint {
    pub seed: u64,
    pub epoch_s: f64,
    pub rate_error_rad_s: [f64; 3],
    pub acceleration_error_rad_s2: [f64; 3],
    /// Corrected physical [rate3, acceleration3], retaining their cross terms.
    pub motion_covariance: [[f64; 6]; 6],
    /// Full 27-dimensional score, including navigation/motion cross covariance.
    pub joint_nees: f64,
}
#[derive(Debug, Serialize)]
pub struct SeededStartupEvents {
    pub seed: u64,
    pub completed: bool,
    pub events: StartupEvents,
}
#[derive(Debug, Serialize)]
pub struct RunFailure {
    pub seed: u64,
    pub epoch_s: f64,
    pub reason: String,
}
#[derive(Debug, Serialize)]
pub struct CheckpointReport {
    pub epoch_s: f64,
    /// Requested runs without a full-state scoring attempt at this checkpoint.
    pub missing_runs: usize,
    /// Requested runs without a derived car-attitude scoring attempt.
    pub car_attitude_missing_runs: usize,
    pub state: ConsistencySummary,
    pub car_attitude: CarAttitudeSummary,
    /// Original physical blocks at this fixed epoch, before statistical gating.
    pub innovations: [PointwiseNisSummary; 4],
}
impl CheckpointReport {
    fn new(
        epoch_s: f64,
        requested_runs: usize,
        mut state: ConsistencySummary,
        mut car_attitude: CarAttitudeSummary,
        innovations: [PointwiseNisSummary; 4],
    ) -> Self {
        let missing_runs = requested_runs - state.attempted_runs;
        let car_attitude_missing_runs = requested_runs - car_attitude.attempted_runs;
        // A full-state scoring failure can prevent the derived observation.
        // Each population must account for its own missing samples.
        for (coordinates, missing) in [
            (&mut state.coordinates[..], missing_runs),
            (&mut car_attitude.coordinates[..], car_attitude_missing_runs),
        ] {
            if missing > 0 {
                for coordinate in coordinates {
                    if coordinate.coverage_95_assessment == CoverageAssessment::Pass {
                        coordinate.coverage_95_assessment = CoverageAssessment::Inconclusive;
                    }
                }
            }
        }
        Self {
            epoch_s,
            missing_runs,
            car_attitude_missing_runs,
            state,
            car_attitude,
            innovations,
        }
    }
}
/// Pooled innovation means are descriptive; no independent-time confidence claim.
#[derive(Clone, Debug, Default, Serialize)]
pub struct InnovationSummary {
    pub physical_block: &'static str,
    pub present: usize,
    pub accepted: usize,
    pub invalid: usize,
    pub mean_dimension_normalized_nis: Option<f64>,
    pub mean_whitened_residual: [f64; 3],
    pub mean_whitened_squared_residual: [f64; 3],
    pub lag_one_product: [f64; 3],
    pub lag_one_pairs: usize,
    pub temporal_scope: &'static str,
}
#[derive(Default)]
struct InnovationAccumulator {
    count: usize,
    accepted: usize,
    invalid: usize,
    nis: f64,
    mean: [f64; 3],
    square: [f64; 3],
    lag: [f64; 3],
    pairs: usize,
    previous: Option<(f64, [f64; 3])>,
}
impl InnovationAccumulator {
    fn observe(&mut self, report: &StepReport, block: usize) {
        let diagnostic = report.diagnostics.blocks[block];
        if !diagnostic.present {
            return;
        }
        let Some(innovation) = diagnostic.innovation else {
            self.invalid += 1;
            return;
        };
        let n = diagnostic.dimension as usize;
        let mut z = [0.0; 3];
        for i in 0..n {
            let corrected = f64::from(innovation.residual[i])
                - (0..i)
                    .map(|j| f64::from(innovation.lower[i][j]) * z[j])
                    .sum::<f64>();
            z[i] = corrected / f64::from(innovation.lower[i][i]);
        }
        if n == 0 || !z.iter().all(|v| v.is_finite()) {
            self.invalid += 1;
            return;
        }
        self.count += 1;
        self.accepted += usize::from(diagnostic.accepted);
        self.nis += f64::from(diagnostic.normalized_innovation_squared) / n as f64;
        for (i, value) in z.iter().enumerate() {
            self.mean[i] += value;
            self.square[i] += value * value;
        }
        if let Some((t, previous)) = self.previous
            && report.epoch_s - t < 0.75
        {
            self.pairs += 1;
            for i in 0..n {
                self.lag[i] += previous[i] * z[i];
            }
        }
        self.previous = Some((report.epoch_s, z));
    }
    fn finish(&self, name: &'static str) -> InnovationSummary {
        InnovationSummary {
            physical_block: name,
            present: self.count + self.invalid,
            accepted: self.accepted,
            invalid: self.invalid,
            mean_dimension_normalized_nis: (self.count > 0).then(|| self.nis / self.count as f64),
            mean_whitened_residual: self.mean.map(|v| v / self.count.max(1) as f64),
            mean_whitened_squared_residual: self.square.map(|v| v / self.count.max(1) as f64),
            lag_one_product: self.lag.map(|v| v / self.pairs.max(1) as f64),
            lag_one_pairs: self.pairs,
            temporal_scope: "Descriptive consecutive pre-gate residual products within a run; excludes run boundaries and gaps >=0.75 s; no independent-time confidence claim.",
        }
    }
}

pub fn run_campaign(config: ConsistencyConfig) -> Result<CampaignReport> {
    ensure!(config.runs > 0, "consistency runs must be positive");
    ensure!(
        config
            .first_seed
            .checked_add((config.runs - 1) as u64)
            .is_some(),
        "seed range overflows u64"
    );
    ensure!(
        config.imu_hz >= 20 && config.imu_hz.is_multiple_of(2),
        "IMU rate must be even and at least 20 Hz"
    );
    ensure!(
        config.covariance_stride > 0 && config.pseudo_stride > 0,
        "strides must be positive"
    );
    ensure!(
        config.assumed_imu_noise_scale.is_finite()
            && config.assumed_imu_noise_scale > 0.0
            && config.assumed_gnss_noise_scale.is_finite()
            && config.assumed_gnss_noise_scale > 0.0,
        "assumed noise scales must be finite and positive"
    );
    ensure!(
        config.physical_imu_noise_scale.is_finite() && config.physical_imu_noise_scale >= 0.0,
        "physical IMU noise scale must be finite and nonnegative"
    );
    ensure!(
        config.duration_s != Some(0),
        "duration override must be positive"
    );
    ensure!(
        config.roll_pitch_amplitude_scale.is_finite()
            && config.roll_pitch_amplitude_scale >= 0.0
            && 0.15 * config.roll_pitch_amplitude_scale < std::f64::consts::FRAC_PI_2,
        "roll/pitch amplitude scale must be nonnegative and keep pitch amplitude below 90 degrees"
    );
    if let Some(phase) = config.gnss_phase_s {
        ensure!(
            phase.is_finite() && phase > 0.0 && phase < 1.0 / f64::from(config.imu_hz),
            "GNSS phase must be strictly inside the final IMU aperture before each half-second boundary"
        );
    }
    ensure!(!config.cases.is_empty(), "select at least one case");
    if let Some(density) = config.joint_rate_density {
        ensure!(
            density.is_finite() && density >= 0.0,
            "joint rate density must be finite and nonnegative"
        );
        ensure!(
            config.covariance_stride == 1,
            "joint rate reference propagates the full covariance every aperture"
        );
    }
    if let Some(motion) = config.rate_acceleration {
        ensure!(
            config.joint_rate_density.is_none(),
            "select either the held-rate or the rate/acceleration reference"
        );
        ensure!(
            motion.jerk_density_rad2_s5.is_finite() && motion.jerk_density_rad2_s5 >= 0.0,
            "angular jerk density must be finite and nonnegative"
        );
        ensure!(
            (1..=32).contains(&motion.integration_substeps),
            "rate/acceleration integration subdivisions must be from 1 to 32"
        );
        ensure!(
            config.covariance_stride == 1,
            "rate/acceleration reference propagates covariance every aperture"
        );
    }
    let selected = if config.cases.iter().any(|name| name == "all") {
        ensure!(config.cases.len() == 1, "use all alone");
        Scenario::ALL.to_vec()
    } else {
        config
            .cases
            .iter()
            .map(|name| {
                Scenario::ALL
                    .iter()
                    .copied()
                    .find(|s| s.name() == name)
                    .ok_or_else(|| anyhow!("unknown covariance case {name}"))
            })
            .collect::<Result<Vec<_>>>()?
    };
    ensure!(
        (config.joint_rate_density.is_none() && config.rate_acceleration.is_none())
            || !selected.iter().any(|s| matches!(s, Scenario::Startup)),
        "joint motion reference does not support the production startup scenario"
    );
    let mut cases = Vec::new();
    for scenario in selected {
        eprintln!(
            "covariance: {} ({} independent runs)",
            scenario.name(),
            config.runs
        );
        cases.push(run_case(scenario, &config)?);
    }
    Ok(CampaignReport {
        schema_version: 1,
        settings: config,
        known_prior_std: PRIOR_STD,
        truth_mount_rpy_deg: MOUNT_DEG,
        truth_initial_accelerometer_bias_sensor: ACCEL_BIAS,
        truth_initial_gyro_bias_sensor: GYRO_BIAS,
        truth_clock_and_lengths: [DELAY_S, HEIGHT_M, REAR_M],
        truth_nominal_imu_white_intensity: NOMINAL_IMU_WHITE_INTENSITY,
        gnss_hz: 2.0,
        conventions: "21 true-minus-estimate errors: ECEF position/velocity, Log(C_es,true C_es,est^T) in ECEF, negative physical accelerometer/gyro bias in sensor axes, Log(C_cs,true C_cs,est^T) in car axes, receiver timestamp offset, antenna height, rear distance. Covariance is after injection/reset at the same epoch.",
        statistical_scope: "Each checkpoint has at most one sample per independent seed. Intervals are pointwise, not suite-wide. Missing/failed runs are explicit; successful subsets cannot establish unconditional consistency. The 92–98% engineering coverage tolerance is a study criterion, not a universal filter guarantee.",
        cases,
    })
}

pub(crate) fn filter_config(
    scenario: Scenario,
    settings: &ConsistencyConfig,
) -> Result<FilterConfig> {
    let mut config = sensor_fusion::Config::default().filter;
    config.calibration.antenna_height = settings.estimate_antenna_height;
    config.noise.imu = SpectralDensity::diagonal(Vector::from_array(
        settings
            .imu_white_noise_family
            .intensity(settings.assumed_imu_noise_scale)
            .map(|q| q as f32),
    ))
    .map_err(|e| anyhow!("IMU Q: {e:?}"))?;
    config.noise.bias_clock =
        SpectralDensity::diagonal(Vector::zeros()).map_err(|e| anyhow!("bias Q: {e:?}"))?;
    if matches!(
        scenario,
        Scenario::BiasRandomWalk | Scenario::BiasGaussMarkov
    ) {
        config.noise.bias_clock = SpectralDensity::diagonal(Vector::from_array([
            4e-8, 4e-8, 4e-8, 1e-9, 1e-9, 1e-9, 0.0,
        ]))
        .map_err(|e| anyhow!("bias Q: {e:?}"))?;
    }
    config.geometry.antenna_fixed_car = Vector3::new(0.7, 0.2, 0.0);
    config.covariance_stride = NonZeroU16::new(settings.covariance_stride).unwrap();
    config.pseudo_measurement_stride = NonZeroU16::new(settings.pseudo_stride).unwrap();
    if !matches!(
        scenario,
        Scenario::Slip | Scenario::SlipQualified | Scenario::Startup
    ) {
        config.gates = InnovationGates {
            gnss_position: 1e12,
            gnss_velocity: 1e12,
            gnss_horizontal_velocity: 1e12,
            rear_axle: 1e12,
            gyro_turn: 1e12,
        };
    }
    Ok(config)
}

fn run_case(scenario: Scenario, settings: &ConsistencyConfig) -> Result<CaseReport> {
    let duration = settings.scenario_duration(scenario);
    let epochs: Vec<u16> = (0..=duration)
        .filter(|t| t % 10 == 0 || *t == duration)
        .collect();
    let mut accumulators: Vec<_> = epochs
        .iter()
        .map(|_| ConsistencyAccumulator::new())
        .collect();
    let mut car_accumulators: Vec<_> = epochs
        .iter()
        .map(|_| CarAttitudeAccumulator::new())
        .collect();
    let mut checkpoint_nis: Vec<_> = epochs
        .iter()
        .map(|_| [3, 3, 2, 2].map(PointwiseNisAccumulator::new))
        .collect();
    let mut innovations: [InnovationAccumulator; 4] = std::array::from_fn(|_| Default::default());
    let mut failures = Vec::new();
    let mut timing_rejections = 0;
    let mut completed = 0;
    let mut startup_events = Vec::new();
    let mut height_learning = Vec::new();
    let mut joint_rate_checkpoints = Vec::new();
    let mut rate_acceleration_checkpoints = Vec::new();
    let mut gyro_innovations = Vec::new();
    let config = filter_config(scenario, settings)?;
    let samples = ideal_inputs(scenario, settings)?;
    for run in 0..settings.runs {
        let seed = settings
            .first_seed
            .checked_add(run as u64)
            .context("seed range overflow")?;
        let mut rng = StdRng::seed_from_u64(seed);
        for block in &mut innovations {
            block.previous = None;
        }
        let result = if matches!(scenario, Scenario::Startup) {
            let mut events = StartupEvents::default();
            let result = startup::run(
                settings,
                config,
                &samples,
                &epochs,
                &mut accumulators,
                &mut car_accumulators,
                &mut checkpoint_nis,
                &mut innovations,
                &mut timing_rejections,
                &mut rng,
                &mut events,
            );
            startup_events.push(SeededStartupEvents {
                seed,
                completed: result.is_ok(),
                events,
            });
            result
        } else {
            let mut gyro = GyroInnovationAccumulator::new(seed);
            let mut height = HeightLearningRecord {
                seed,
                completed: false,
                initial: None,
                final_state: None,
                checkpoints: Vec::new(),
            };
            let result = run_known_prior(
                scenario,
                settings,
                config,
                &samples,
                &epochs,
                &mut accumulators,
                &mut car_accumulators,
                &mut checkpoint_nis,
                &mut innovations,
                &mut timing_rejections,
                &mut rng,
                &mut height,
                &mut joint_rate_checkpoints,
                &mut rate_acceleration_checkpoints,
                &mut gyro,
            );
            if settings.rate_acceleration.is_some() {
                gyro_innovations.push(gyro.summarize(result.is_ok()));
            }
            height.completed = result.is_ok();
            height_learning.push(height);
            result
        };
        match result {
            Ok(()) => completed += 1,
            Err((epoch_s, reason)) => failures.push(RunFailure {
                seed,
                epoch_s,
                reason,
            }),
        }
    }
    let block_names = ["gnss_position", "gnss_velocity", "rear_axle", "gyro_turn"];
    Ok(CaseReport {
        scenario,
        model_contract: scenario.contract(),
        duration_s: duration,
        effective_truth_imu_white_intensity: settings
            .imu_white_noise_family
            .intensity(settings.physical_imu_scale(scenario)),
        effective_assumed_imu_white_intensity: settings
            .imu_white_noise_family
            .intensity(settings.assumed_imu_noise_scale),
        effective_gnss_phase_s: settings.gnss_phase(),
        height_excitation: height_excitation(scenario, settings),
        requested_runs: settings.runs,
        completed_runs: completed,
        failures,
        timing_rejections,
        startup_events,
        height_learning,
        joint_rate_checkpoints,
        rate_acceleration_checkpoints,
        gyro_innovations,
        checkpoints: epochs
            .iter()
            .zip(accumulators)
            .zip(checkpoint_nis)
            .zip(car_accumulators)
            .map(|(((epoch, acc), nis), car)| {
                CheckpointReport::new(
                    f64::from(*epoch),
                    settings.runs,
                    acc.summarize(),
                    car.summarize(),
                    nis.map(|n| n.summarize()),
                )
            })
            .collect(),
        innovations: std::array::from_fn(|i| innovations[i].finish(block_names[i])),
    })
}

/// Both methods receive exactly the same prior and physical sensor draws.
/// The experiment changes the estimator, never the truth generator.
enum CampaignFilter {
    Production(Box<NavigationFilter>),
    JointRate(Box<super::joint_rate::JointRateFilter>),
    RateAcceleration(Box<super::rate_acceleration::RateAccelerationFilter>),
}

impl CampaignFilter {
    fn new(
        config: FilterConfig,
        nominal: NominalState,
        prior: Udu<21>,
        settings: &ConsistencyConfig,
    ) -> Result<Self> {
        if let Some(motion) = settings.rate_acceleration {
            return Ok(Self::RateAcceleration(Box::new(
                super::rate_acceleration::RateAccelerationFilter::new(
                    config,
                    nominal,
                    prior,
                    0.0,
                    motion.jerk_density_rad2_s5,
                    usize::from(motion.integration_substeps),
                )?,
            )));
        }
        match settings.joint_rate_density {
            Some(density) => Ok(Self::JointRate(Box::new(
                super::joint_rate::JointRateFilter::new(config, nominal, prior, 0.0, density)?,
            ))),
            None => NavigationFilter::new(config, nominal, prior, 0.0)
                .map(|filter| Self::Production(Box::new(filter)))
                .map_err(|error| anyhow!("production construction: {error:?}")),
        }
    }

    fn snapshot(&self) -> Result<NavigationSnapshot> {
        match self {
            Self::Production(filter) => filter
                .snapshot()
                .map_err(|error| anyhow!("production snapshot: {error:?}")),
            Self::JointRate(filter) => filter.snapshot(),
            Self::RateAcceleration(filter) => filter.snapshot(),
        }
    }

    fn step(&mut self, interval: ImuInterval, observations: Observations) -> Result<StepReport> {
        match self {
            Self::Production(filter) => filter
                .step(interval, observations)
                .map_err(|error| anyhow!("production step: {error:?}")),
            Self::JointRate(filter) => filter.step(interval, observations),
            Self::RateAcceleration(filter) => filter.step(interval, observations),
        }
    }

    fn rate_checkpoint(
        &self,
        seed: u64,
        snapshot: &NavigationSnapshot,
        truth: &[f64; 23],
        ideal: ImuInput,
    ) -> Result<Option<RateCheckpoint>> {
        match self {
            Self::Production(_) | Self::RateAcceleration(_) => Ok(None),
            Self::JointRate(filter) => {
                let rate = filter.rate_snapshot();
                let error_rad_s = std::array::from_fn(|axis| {
                    f64::from(ideal.angular_rate[axis]) - rate.mean_rad_s[axis]
                });
                let navigation_error = state_error(truth, &snapshot.state.to_array());
                let joint_nees =
                    filter.physical_rate_joint_nees(&navigation_error, &error_rad_s)?;
                Ok(Some(RateCheckpoint {
                    seed,
                    epoch_s: rate.epoch_s,
                    error_rad_s,
                    covariance_rad2_s2: rate.covariance_rad2_s2,
                    joint_nees,
                }))
            }
        }
    }

    fn acceleration_checkpoint(
        &self,
        seed: u64,
        snapshot: &NavigationSnapshot,
        truth: &[f64; 23],
        body: &RigidBodySample,
    ) -> Result<Option<RateAccelerationCheckpoint>> {
        let Self::RateAcceleration(filter) = self else {
            return Ok(None);
        };
        let motion = filter.motion_snapshot();
        let (rate, acceleration) = physical_angular_motion(body);
        let rate_error_rad_s = std::array::from_fn(|i| rate[i] - motion.rate_rad_s[i]);
        let acceleration_error_rad_s2 =
            std::array::from_fn(|i| acceleration[i] - motion.acceleration_rad_s2[i]);
        let navigation_error = state_error(truth, &snapshot.state.to_array());
        Ok(Some(RateAccelerationCheckpoint {
            seed,
            epoch_s: motion.epoch_s,
            rate_error_rad_s,
            acceleration_error_rad_s2,
            motion_covariance: motion.covariance,
            joint_nees: filter.motion_joint_nees(
                &navigation_error,
                &rate_error_rad_s,
                &acceleration_error_rad_s2,
            )?,
        }))
    }
}

/// Differentiate the sensor components of the physical inertial rate. The
/// fixed-frame Earth rate rotates in car coordinates, contributing -omega×Earth.
fn physical_angular_motion(body: &RigidBodySample) -> ([f64; 3], [f64; 3]) {
    let earth_car =
        Matrix::from_rows(body.car_to_ecef).T() * Vector::from_array([0.0, 0.0, 7.292_115e-5]);
    let omega = Vector::from_array(body.angular_rate_car_radps);
    let alpha = Vector::from_array(body.angular_accel_car_radps2);
    let car_to_sensor = Matrix::from_rows(
        quaternion_matrix(quat_from_rpy_deg(MOUNT_DEG[0], MOUNT_DEG[1], MOUNT_DEG[2])).unwrap(),
    )
    .T();
    (
        (car_to_sensor * (omega + earth_car)).into_array(),
        (car_to_sensor * (alpha - omega.cross(&earth_car))).into_array(),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_known_prior(
    scenario: Scenario,
    settings: &ConsistencyConfig,
    config: FilterConfig,
    inputs: &[ImuInput],
    epochs: &[u16],
    accumulators: &mut [ConsistencyAccumulator],
    car_accumulators: &mut [CarAttitudeAccumulator],
    checkpoint_nis: &mut [[PointwiseNisAccumulator; 4]],
    innovations: &mut [InnovationAccumulator; 4],
    timing_rejections: &mut usize,
    rng: &mut StdRng,
    height: &mut HeightLearningRecord,
    rate_checkpoints: &mut Vec<RateCheckpoint>,
    acceleration_checkpoints: &mut Vec<RateAccelerationCheckpoint>,
    gyro_innovations: &mut GyroInnovationAccumulator,
) -> std::result::Result<(), (f64, String)> {
    let initial_truth = truth_state(scenario, 0.0, settings.roll_pitch_amplitude_scale);
    let true_state =
        NominalState::from_array(initial_truth).map_err(|e| (0.0, format!("truth: {e:?}")))?;
    let perturbation = Vector::from_fn(|i, _| (-PRIOR_STD[i] * gaussian(rng)) as f32);
    let nominal = true_state
        .inject(&perturbation)
        .map_err(|e| (0.0, format!("initial perturbation: {e:?}")))?;
    let prior = Udu::from_diagonal(Vector::from_array(PRIOR_STD.map(|s| (s * s) as f32)))
        .map_err(|e| (0.0, format!("prior: {e:?}")))?;
    let mut filter = CampaignFilter::new(config, nominal, prior, settings)
        .map_err(|e| (0.0, format!("construction: {e:?}")))?;
    let snapshot = filter
        .snapshot()
        .map_err(|e| (0.0, format!("snapshot: {e:?}")))?;
    score(&snapshot, &initial_truth, &mut accumulators[0]).map_err(|e| (0.0, e.to_string()))?;
    car_accumulators[0]
        .observe(&snapshot, &initial_truth)
        .map_err(|e| (0.0, format!("car attitude: {e}")))?;
    height.initial = Some(HeightEndpoint::from_snapshot(&snapshot));
    let mut next_checkpoint = 1;
    let dt = 1.0 / f64::from(settings.imu_hz);
    let white_scales = settings
        .imu_white_noise_family
        .scales(settings.physical_imu_scale(scenario));
    // Separate streams keep the IMU realization identical when fixes are
    // withheld or receiver-model variants are compared with the same seed.
    let mut bias_rng = StdRng::seed_from_u64(rng.random());
    let mut gnss_rng = StdRng::seed_from_u64(rng.random());
    let bias_process = |density: f64| match scenario {
        Scenario::BiasRandomWalk => BiasProcess::RandomWalk {
            density: [density; 3],
        },
        Scenario::BiasGaussMarkov => BiasProcess::GaussMarkov {
            stationary_std: [density * 10.0_f64.sqrt(); 3],
            correlation_time_s: [20.0; 3],
        },
        _ => BiasProcess::Constant,
    };
    let accel_bias = sample_bias_history(
        AxisNoise {
            bias: ACCEL_BIAS,
            bias_process: bias_process(2e-4),
            white_noise_density: [0.0; 3],
        },
        inputs.len(),
        f64::from(settings.imu_hz),
        &mut bias_rng,
    )
    .map_err(|e| (0.0, e.to_string()))?;
    let gyro_bias = sample_bias_history(
        AxisNoise {
            bias: GYRO_BIAS,
            bias_process: bias_process(1e-9_f64.sqrt()),
            white_noise_density: [0.0; 3],
        },
        inputs.len(),
        f64::from(settings.imu_hz),
        &mut bias_rng,
    )
    .map_err(|e| (0.0, e.to_string()))?;
    let mut receiver_error = [0.0; 6];
    if matches!(scenario, Scenario::GnssColored) {
        for (value, sigma) in receiver_error
            .iter_mut()
            .zip([0.8, 0.8, 1.2, 0.05, 0.05, 0.08])
        {
            *value = sigma * gaussian(&mut gnss_rng);
        }
    }
    for (i, ideal) in inputs.iter().enumerate() {
        let start = i as f64 / f64::from(settings.imu_hz);
        let end = (i + 1) as f64 / f64::from(settings.imu_hz);
        let input = add_imu_noise(
            *ideal,
            dt,
            white_scales,
            accel_bias[i].mean,
            gyro_bias[i].mean,
            rng,
        );
        let physical_fix_time = if settings.gnss_phase_s.is_some() {
            end - settings.gnss_phase()
        } else {
            // Preserve the previous arithmetic as well as its midpoint convention.
            (start + end) * 0.5
        };
        let gnss = if (i + 1) % (usize::from(settings.imu_hz) / 2) == 0 {
            let fix = gnss_observation(
                scenario,
                physical_fix_time,
                settings,
                &mut gnss_rng,
                &mut receiver_error,
            )
            .map_err(|e| (end, e.to_string()))?;
            scenario.gnss_visible(physical_fix_time).then_some(fix)
        } else {
            None
        };
        let active = scenario.constraints();
        let report = filter
            .step(
                ImuInterval {
                    start_s: start,
                    end_s: end,
                    input,
                },
                Observations {
                    gnss,
                    constraints: ConstraintValidity {
                        rear_axle: active,
                        gyro_turn: active,
                    },
                },
            )
            .map_err(|e| (end, format!("filter step: {e:?}")))?;
        *timing_rejections += usize::from(report.timing_rejected);
        if let CampaignFilter::RateAcceleration(motion) = &filter {
            let diagnostic = motion
                .gyro_diagnostic()
                .ok_or_else(|| (end, "missing completed-aperture gyro diagnostic".into()))?;
            gyro_innovations
                .observe(diagnostic)
                .map_err(|error| (end, format!("gyro innovation: {error}")))?;
        }
        for (block, accumulator) in innovations.iter_mut().enumerate() {
            accumulator.observe(&report, block);
        }
        if next_checkpoint < epochs.len()
            && i + 1 == usize::from(epochs[next_checkpoint]) * usize::from(settings.imu_hz)
        {
            observe_checkpoint_nis(&report, &mut checkpoint_nis[next_checkpoint]);
            let snapshot = filter
                .snapshot()
                .map_err(|e| (end, format!("snapshot: {e:?}")))?;
            let mut truth = truth_state(scenario, end, settings.roll_pitch_amplitude_scale);
            truth[10..13].copy_from_slice(&accel_bias[i].end.map(|x| -x));
            truth[13..16].copy_from_slice(&gyro_bias[i].end.map(|x| -x));
            score(&snapshot, &truth, &mut accumulators[next_checkpoint])
                .map_err(|e| (end, e.to_string()))?;
            car_accumulators[next_checkpoint]
                .observe(&snapshot, &truth)
                .map_err(|e| (end, format!("car attitude: {e}")))?;
            if i + 1 == inputs.len() {
                height.final_state = Some(HeightEndpoint::from_snapshot(&snapshot));
            }
            if matches!(scenario, Scenario::RateTransitions) {
                height
                    .checkpoints
                    .push(HeightEndpoint::from_snapshot(&snapshot));
            }
            if let Some(rate) = filter
                .rate_checkpoint(height.seed, &snapshot, &truth, *ideal)
                .map_err(|error| (end, format!("joint rate score: {error}")))?
            {
                rate_checkpoints.push(rate);
            }
            if let Some(motion) = filter
                .acceleration_checkpoint(
                    height.seed,
                    &snapshot,
                    &truth,
                    &trajectory(scenario, end, settings.roll_pitch_amplitude_scale),
                )
                .map_err(|error| (end, format!("joint rate/acceleration score: {error}")))?
            {
                acceleration_checkpoints.push(motion);
            }
            next_checkpoint += 1;
        }
    }
    Ok(())
}

fn observe_checkpoint_nis(report: &StepReport, accumulators: &mut [PointwiseNisAccumulator; 4]) {
    for (block, accumulator) in report.diagnostics.blocks.iter().zip(accumulators) {
        if block.present {
            // Invalid values are retained as failure counts by the accumulator.
            let _ = accumulator.observe(
                f64::from(block.normalized_innovation_squared),
                block.accepted,
            );
        }
    }
}

fn score(
    snapshot: &NavigationSnapshot,
    truth: &[f64; 23],
    accumulator: &mut ConsistencyAccumulator,
) -> std::result::Result<(), super::consistency_stats::CovarianceFailure> {
    let error = state_error(truth, &snapshot.state.to_array());
    let covariance =
        std::array::from_fn(|i| std::array::from_fn(|j| f64::from(snapshot.covariance[(i, j)])));
    // The accumulator records failures; never regularize an invalid covariance.
    accumulator.observe(&error, &covariance)
}

/// Exact left rotation residual, robust to the quaternion's double cover.
pub fn rotation_error(truth: [f64; 4], estimate: [f64; 4]) -> [f64; 3] {
    if truth == [0.0; 4]
        || estimate == [0.0; 4]
        || !truth.iter().chain(&estimate).all(|x| x.is_finite())
    {
        return [f64::NAN; 3];
    }
    let mut q = quat_mul(truth, quat_conj(estimate));
    if q[0] < 0.0 {
        q = q.map(|v| -v);
    }
    let norm = q[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
    let scale = if norm < 1e-12 {
        2.0
    } else {
        2.0 * norm.atan2(q[0]) / norm
    };
    [q[1] * scale, q[2] * scale, q[3] * scale]
}
pub fn state_error(truth: &[f64; 23], estimate: &[f64; 23]) -> [f64; 21] {
    let mut error = [0.0; 21];
    for i in 0..6 {
        error[i] = truth[i] - estimate[i];
    }
    error[6..9].copy_from_slice(&rotation_error(
        truth[6..10].try_into().unwrap(),
        estimate[6..10].try_into().unwrap(),
    ));
    for i in 0..6 {
        error[9 + i] = truth[10 + i] - estimate[10 + i];
    }
    error[15..18].copy_from_slice(&rotation_error(
        truth[16..20].try_into().unwrap(),
        estimate[16..20].try_into().unwrap(),
    ));
    for i in 0..3 {
        error[18 + i] = truth[20 + i] - estimate[20 + i];
    }
    error
}
pub(crate) fn truth_state(scenario: Scenario, time: f64, roll_pitch_scale: f64) -> [f64; 23] {
    let motion = trajectory(scenario, time, roll_pitch_scale);
    let point = motion.point([REAR_M, 0.0, 0.0]);
    let mount = quat_from_rpy_deg(MOUNT_DEG[0], MOUNT_DEG[1], MOUNT_DEG[2]);
    let c_es = Matrix::from_rows(motion.car_to_ecef)
        * Matrix::from_rows(quaternion_matrix(mount).unwrap());
    let q_es = Quaternion::from_rotation_matrix(&c_es)
        .unwrap()
        .into_array();
    let mut truth = [0.0; 23];
    truth[0..3].copy_from_slice(&point.position_ecef_m);
    truth[3..6].copy_from_slice(&point.velocity_ecef_mps);
    truth[6..10].copy_from_slice(&q_es);
    truth[10..13].copy_from_slice(&ACCEL_BIAS.map(|v| -v));
    truth[13..16].copy_from_slice(&GYRO_BIAS.map(|v| -v));
    truth[16..20].copy_from_slice(&mount);
    truth[20..23].copy_from_slice(&[DELAY_S, HEIGHT_M, REAR_M]);
    truth
}
fn ideal_inputs(scenario: Scenario, settings: &ConsistencyConfig) -> Result<Vec<ImuInput>> {
    let hz = settings.imu_hz;
    let dt = 1.0 / f64::from(hz);
    let mount = quat_from_rpy_deg(MOUNT_DEG[0], MOUNT_DEG[1], MOUNT_DEG[2]);
    (0..usize::from(settings.scenario_duration(scenario)) * usize::from(hz))
        .map(|i| {
            let start = i as f64 / f64::from(hz);
            let mut force = [0.0; 3];
            let mut rate = [0.0; 3];
            // Simpson quadrature over the entire aperture, using continuous truth.
            for (fraction, weight) in [(0.0, 1.0 / 6.0), (0.5, 4.0 / 6.0), (1.0, 1.0 / 6.0)] {
                let sample = trajectory(
                    scenario,
                    start + fraction * dt,
                    settings.roll_pitch_amplitude_scale,
                )
                .imu([REAR_M, 0.0, 0.0], mount)
                .context("invalid rigid-body IMU")?;
                for axis in 0..3 {
                    force[axis] += weight * sample.accel_sensor_mps2[axis];
                    rate[axis] += weight * sample.gyro_sensor_radps[axis];
                }
            }
            Ok(ImuInput {
                specific_force: Vector3::from_array(force.map(|v| v as f32)),
                angular_rate: Vector3::from_array(rate.map(|v| v as f32)),
            })
        })
        .collect()
}
fn gnss_observation(
    scenario: Scenario,
    time: f64,
    settings: &ConsistencyConfig,
    rng: &mut StdRng,
    previous: &mut [f64; 6],
) -> Result<GnssObservation> {
    let point = trajectory(scenario, time, settings.roll_pitch_amplitude_scale).point([
        REAR_M + 0.7,
        0.2,
        -HEIGHT_M,
    ]);
    let std = if matches!(scenario, Scenario::Startup) {
        [0.8, 0.8, 0.8, 0.05, 0.05, 0.08]
    } else {
        [0.8, 0.8, 1.2, 0.05, 0.05, 0.08]
    };
    let rho = if matches!(scenario, Scenario::GnssColored) {
        (-0.5_f64 / 5.0).exp()
    } else {
        0.0
    };
    for i in 0..6 {
        previous[i] = rho * previous[i] + (1.0 - rho * rho).sqrt() * std[i] * gaussian(rng);
    }
    let correlation = if matches!(scenario, Scenario::GnssCorrelated) {
        0.6
    } else {
        0.0
    };
    let mut covariance = Matrix::<6, 6>::from_fn(|i, j| {
        if i == j {
            (std[i] * std[i]) as f32
        } else {
            0.0
        }
    });
    for axis in 0..3 {
        previous[axis + 3] = correlation * previous[axis] / std[axis] * std[axis + 3]
            + (1.0_f64 - correlation * correlation).sqrt() * previous[axis + 3];
        covariance[(axis, axis + 3)] = (correlation * std[axis] * std[axis + 3]) as f32;
        covariance[(axis + 3, axis)] = covariance[(axis, axis + 3)];
    }
    covariance *= settings.assumed_gnss_noise_scale.powi(2) as f32;
    Ok(GnssObservation {
        stamp_s: time + DELAY_S,
        position_e: Position::from_array(std::array::from_fn(|i| {
            point.position_ecef_m[i] + previous[i]
        })),
        velocity_e: Vector3::from_array(std::array::from_fn(|i| {
            (point.velocity_ecef_mps[i] + previous[i + 3]) as f32
        })),
        velocity_projection: if settings.use_gnss_velocity {
            VelocityProjection::Ecef
        } else {
            VelocityProjection::Unavailable
        },
        covariance: MeasurementCovariance::correlated(covariance)
            .map_err(|e| anyhow!("receiver covariance: {e:?}"))?,
    })
}

/// Smooth analytic rear-axle trajectory, with yaw along its path tangent.
fn trajectory(scenario: Scenario, t: f64, roll_pitch_scale: f64) -> RigidBodySample {
    if matches!(scenario, Scenario::RateTransitions) {
        let (time, speed, acceleration) = transition_time(t);
        let mut sample = trajectory(Scenario::FigureEightPitchRoll, time, roll_pitch_scale);
        for i in 0..3 {
            sample.reference.acceleration_ecef_mps2[i] =
                sample.reference.acceleration_ecef_mps2[i] * speed * speed
                    + sample.reference.velocity_ecef_mps[i] * acceleration;
            sample.reference.velocity_ecef_mps[i] *= speed;
            sample.angular_accel_car_radps2[i] = sample.angular_accel_car_radps2[i] * speed * speed
                + sample.angular_rate_car_radps[i] * acceleration;
            sample.angular_rate_car_radps[i] *= speed;
        }
        return sample;
    }
    let mut p = [0.0; 3];
    let mut v = [0.0; 3];
    let mut a = [0.0; 3];
    let mut omega = [0.0; 3];
    let mut alpha = [0.0; 3];
    let mut yaw: f64 = 0.0;
    let mut roll: f64 = 0.0;
    let mut pitch: f64 = 0.0;
    match scenario {
        Scenario::Propagation | Scenario::Stationary => {}
        Scenario::AccelBrake => {
            let w = std::f64::consts::TAU / 30.0;
            p[0] = 8.0 * t + 6.0 / w * (1.0 - (w * t).cos());
            v[0] = 8.0 + 6.0 * (w * t).sin();
            a[0] = 6.0 * w * (w * t).cos();
        }
        Scenario::LeftTurn | Scenario::RightTurn => {
            let w = if matches!(scenario, Scenario::LeftTurn) {
                -0.15
            } else {
                0.15
            };
            yaw = w * t;
            p = [8.0 / w * yaw.sin(), 8.0 / w * (1.0 - yaw.cos()), 0.0];
            v = [8.0 * yaw.cos(), 8.0 * yaw.sin(), 0.0];
            a = [-8.0 * w * yaw.sin(), 8.0 * w * yaw.cos(), 0.0];
            omega[2] = w;
        }
        Scenario::PitchRoll => {
            yaw = 0.1 * t;
            omega[2] = 0.1;
        }
        _ => {
            let (u, ud, udd) = if matches!(scenario, Scenario::Startup) {
                let d = (t - 5.0).max(0.0);
                if d < 10.0 {
                    let k = std::f64::consts::PI / 10.0;
                    (
                        0.5 * (d - (k * d).sin() / k),
                        0.5 * (1.0 - (k * d).cos()),
                        0.5 * k * (k * d).sin(),
                    )
                } else {
                    (d - 5.0, 1.0, 0.0)
                }
            } else {
                (t, 1.0, 0.0)
            };
            let w = 0.12;
            let q = w * u;
            p = [40.0 * q.sin(), 20.0 * (2.0 * q).sin(), 0.0];
            let vu = [40.0 * w * q.cos(), 40.0 * w * (2.0 * q).cos()];
            let au = [-40.0 * w * w * q.sin(), -80.0 * w * w * (2.0 * q).sin()];
            let ju = [
                -40.0 * w * w * w * q.cos(),
                -160.0 * w * w * w * (2.0 * q).cos(),
            ];
            for i in 0..2 {
                v[i] = vu[i] * ud;
                a[i] = au[i] * ud * ud + vu[i] * udd;
            }
            let speed2 = vu[0] * vu[0] + vu[1] * vu[1];
            let cross = vu[0] * au[1] - vu[1] * au[0];
            let rate = cross / speed2;
            let angular_accel = (vu[0] * ju[1] - vu[1] * ju[0]) / speed2
                - cross * 2.0 * (vu[0] * au[0] + vu[1] * au[1]) / (speed2 * speed2);
            yaw = vu[1].atan2(vu[0]);
            omega[2] = rate * ud;
            alpha[2] = angular_accel * ud * ud + rate * udd;
            if matches!(scenario, Scenario::Slip | Scenario::SlipQualified) {
                yaw += 7.0_f64.to_radians();
            }
        }
    }
    if matches!(
        scenario,
        Scenario::PitchRoll | Scenario::FigureEightPitchRoll
    ) {
        roll = 0.1 * roll_pitch_scale * (0.3 * t).sin();
        pitch = 0.15 * roll_pitch_scale * (0.2 * t).sin();
        let rd = 0.03 * roll_pitch_scale * (0.3 * t).cos();
        let pd = 0.03 * roll_pitch_scale * (0.2 * t).cos();
        let rdd = -0.009 * roll_pitch_scale * (0.3 * t).sin();
        let pdd = -0.006 * roll_pitch_scale * (0.2 * t).sin();
        let yd = omega[2];
        let ydd = alpha[2];
        // Euler-angle derivatives must be transformed together. Adding roll and
        // pitch derivatives to the planar body rate would omit the yaw coupling.
        omega = [
            rd - yd * pitch.sin(),
            pd * roll.cos() + yd * roll.sin() * pitch.cos(),
            -pd * roll.sin() + yd * roll.cos() * pitch.cos(),
        ];
        alpha = [
            rdd - ydd * pitch.sin() - yd * pitch.cos() * pd,
            pdd * roll.cos() - pd * roll.sin() * rd
                + ydd * roll.sin() * pitch.cos()
                + yd * (roll.cos() * rd * pitch.cos() - roll.sin() * pitch.sin() * pd),
            -pdd * roll.sin() - pd * roll.cos() * rd
                + ydd * roll.cos() * pitch.cos()
                + yd * (-roll.sin() * rd * pitch.cos() - roll.cos() * pitch.sin() * pd),
        ];
    }
    RigidBodySample::from_local_ned(
        ANCHOR,
        p,
        v,
        a,
        quat_from_rpy_deg(roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()),
        omega,
        alpha,
    )
    .unwrap()
}

/// C2 physical time warp: the trajectory is held during both quiet segments.
fn transition_time(time: f64) -> (f64, f64, f64) {
    let duration = 30.0;
    let frequency = std::f64::consts::PI / duration;
    if time <= 120.0 {
        (0.0, 0.0, 0.0)
    } else if time < 150.0 {
        let t = time - 120.0;
        (
            0.5 * (t - (frequency * t).sin() / frequency),
            0.5 * (1.0 - (frequency * t).cos()),
            0.5 * frequency * (frequency * t).sin(),
        )
    } else if time <= 450.0 {
        (15.0 + time - 150.0, 1.0, 0.0)
    } else if time < 480.0 {
        let t = time - 450.0;
        (
            315.0 + 0.5 * (t + (frequency * t).sin() / frequency),
            0.5 * (1.0 + (frequency * t).cos()),
            -0.5 * frequency * (frequency * t).sin(),
        )
    } else {
        (330.0, 0.0, 0.0)
    }
}

fn height_excitation(scenario: Scenario, settings: &ConsistencyConfig) -> HeightExcitation {
    let mut first_direction = None;
    let mut rate_squared = 0.0;
    let mut direction_change_squared = 0.0;
    let mut sampled_epochs = 0;
    for fix in 1..=usize::from(settings.scenario_duration(scenario)) * 2 {
        let epoch = fix as f64 * 0.5 - settings.gnss_phase();
        if !scenario.gnss_visible(epoch) {
            continue;
        }
        let motion = trajectory(scenario, epoch, settings.roll_pitch_amplitude_scale);
        let direction: [f64; 3] = std::array::from_fn(|i| motion.car_to_ecef[i][2]);
        let initial = first_direction.get_or_insert(direction);
        direction_change_squared += direction
            .iter()
            .zip(initial.iter())
            .map(|(value, first)| (value - first).powi(2))
            .sum::<f64>();
        rate_squared +=
            motion.angular_rate_car_radps[0].powi(2) + motion.angular_rate_car_radps[1].powi(2);
        sampled_epochs += 1;
    }
    let divisor = sampled_epochs.max(1) as f64;
    HeightExcitation {
        sampled_epochs,
        transverse_angular_rate_rms_radps: (rate_squared / divisor).sqrt(),
        height_axis_change_rms: (direction_change_squared / divisor).sqrt(),
    }
}

fn add_imu_noise(
    mut input: ImuInput,
    dt: f64,
    white_scales: [f64; 6],
    accel_bias: [f64; 3],
    gyro_bias: [f64; 3],
    rng: &mut StdRng,
) -> ImuInput {
    for axis in 0..3 {
        // Always draw both families, including a disabled family. At a fixed
        // rate this preserves paired realizations across family/policy changes.
        input.specific_force[axis] +=
            (accel_bias[axis] + gaussian(rng) * 0.01 / dt.sqrt() * white_scales[axis]) as f32;
        input.angular_rate[axis] += (gyro_bias[axis]
            + gaussian(rng) * 1e-7_f64.sqrt() / dt.sqrt() * white_scales[axis + 3])
            as f32;
    }
    input
}

pub(crate) fn gaussian(rng: &mut StdRng) -> f64 {
    let u = rng.random::<f64>().max(f64::MIN_POSITIVE);
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * rng.random::<f64>()).cos()
}

impl CampaignReport {
    pub fn write(&self, directory: &Path) -> Result<()> {
        std::fs::create_dir_all(directory)?;
        let file = std::fs::File::create(directory.join("report.json"))?;
        serde_json::to_writer_pretty(std::io::BufWriter::new(file), self)?;
        let mut csv = String::from(
            "case,epoch_s,coordinate,group,valid_runs,missing_runs,failed_runs,mean_error,rmse,predicted_rms_sigma,coverage_95,coverage_wilson_lower,coverage_wilson_upper,coverage_assessment\n",
        );
        for case in &self.cases {
            for checkpoint in &case.checkpoints {
                for (coordinates, valid_runs, missing_runs, failed_runs) in [
                    (
                        &checkpoint.state.coordinates[..],
                        checkpoint.state.valid_runs,
                        checkpoint.missing_runs,
                        checkpoint.state.failed_runs,
                    ),
                    (
                        &checkpoint.car_attitude.coordinates[..],
                        checkpoint.car_attitude.valid_runs,
                        checkpoint.car_attitude_missing_runs,
                        checkpoint.car_attitude.failed_runs,
                    ),
                ] {
                    for coordinate in coordinates {
                        let interval = coordinate.coverage_95.wilson_95_pointwise;
                        use std::fmt::Write;
                        writeln!(
                            csv,
                            "{},{},{},{},{},{},{},{},{},{},{},{},{},{:?}",
                            case.scenario.name(),
                            checkpoint.epoch_s,
                            coordinate.coordinate,
                            coordinate.group,
                            valid_runs,
                            missing_runs,
                            failed_runs,
                            optional(coordinate.mean_error),
                            optional(coordinate.rmse),
                            optional(coordinate.predicted_rms_uncertainty),
                            optional(coordinate.coverage_95.observed_probability),
                            optional(interval.map(|i| i.lower)),
                            optional(interval.map(|i| i.upper)),
                            coordinate.coverage_95_assessment
                        )?;
                    }
                }
            }
        }
        std::fs::write(directory.join("coordinates.csv"), csv)?;
        std::fs::write(directory.join("summary.md"), self.summary())?;
        Ok(())
    }
    pub fn summary(&self) -> String {
        use std::fmt::Write;
        let mut text = String::from(
            "# Covariance consistency campaign\n\nEach row uses independent runs at the final physical checkpoint. NEES is divided by state dimension. Intervals are pointwise; a row is not a suite-wide qualification.\n\n| Case | Completed runs | Valid at final | Full NEES / 21 | 95% reference | Range of marginal 95% coverage | Timing rejects |\n|---|---:|---:|---:|---|---|---:|\n",
        );
        for case in &self.cases {
            let last = case.checkpoints.last().unwrap();
            let cover: Vec<_> = last
                .state
                .coordinates
                .iter()
                .filter_map(|c| c.coverage_95.observed_probability)
                .collect();
            let range = if cover.is_empty() {
                "unavailable".into()
            } else {
                format!(
                    "{:.1}%–{:.1}%",
                    cover.iter().copied().fold(f64::INFINITY, f64::min) * 100.0,
                    cover.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 100.0
                )
            };
            let interval = last
                .state
                .full_state
                .normalized_mean_95_reference
                .map(|i| format!("{:.3}–{:.3}", i.lower, i.upper))
                .unwrap_or_else(|| "unavailable".into());
            writeln!(
                text,
                "| {} | {}/{} | {} | {} | {} | {} | {} |",
                case.scenario.name(),
                case.completed_runs,
                case.requested_runs,
                last.state.valid_runs,
                optional(last.state.full_state.normalized_mean_nees),
                interval,
                range,
                case.timing_rejections
            )
            .unwrap();
        }
        if !self.settings.use_gnss_velocity {
            text.push_str("\nDiagnostic receiver selection: GNSS position only. Velocity measurements and their noise draws are generated but withheld from the likelihood. This is an isolation experiment, not a deployment recommendation.\n");
        }
        text.push_str("\n## Interpretation\n\nCovariance failures and missing estimates are explicit in report.json. Coverage PASS refers only to the declared marginal 95% engineering range, not joint consistency, innovation whiteness, or production readiness. Inspect state blocks, mean errors, 68/95/99% coverage, correlations, pre-gate innovations, and model contracts in the full report.\n");
        for case in &self.cases {
            writeln!(
                text,
                "\n- **{}:** {}",
                case.scenario.name(),
                case.model_contract
            )
            .unwrap();
        }
        text
    }
    /// Uses the existing Diagnostics page and shared timeline.
    pub fn plot_data(&self) -> PlotData {
        let mut data = PlotData::default();
        for case in &self.cases {
            let name = case.scenario.name();
            data.consistency_nees.push(Trace {
                name: format!("{name}: full NEES / 21"),
                points: case
                    .checkpoints
                    .iter()
                    .filter_map(|p| {
                        p.state
                            .full_state
                            .normalized_mean_nees
                            .map(|v| [p.epoch_s, v])
                    })
                    .collect(),
            });
            data.consistency_nees.push(Trace {
                name: format!("{name}: car attitude NEES / 3"),
                points: case
                    .checkpoints
                    .iter()
                    .filter_map(|p| {
                        p.car_attitude
                            .nees
                            .normalized_mean_nees
                            .map(|v| [p.epoch_s, v])
                    })
                    .collect(),
            });
            for upper in [false, true] {
                data.consistency_nees.push(Trace {
                    name: format!(
                        "{name}: full-state pointwise 95% {} reference",
                        if upper { "upper" } else { "lower" }
                    ),
                    points: case
                        .checkpoints
                        .iter()
                        .filter_map(|p| {
                            p.state
                                .full_state
                                .normalized_mean_95_reference
                                .map(|interval| {
                                    [
                                        p.epoch_s,
                                        if upper {
                                            interval.upper
                                        } else {
                                            interval.lower
                                        },
                                    ]
                                })
                        })
                        .collect(),
                });
            }
            for i in 0..21 {
                data.consistency_coverage.push(Trace {
                    name: format!("{name}: state {i} 95% coverage"),
                    points: case
                        .checkpoints
                        .iter()
                        .filter_map(|p| {
                            p.state.coordinates[i]
                                .coverage_95
                                .observed_probability
                                .map(|v| [p.epoch_s, v])
                        })
                        .collect(),
                });
                data.consistency_error_scale.push(Trace {
                    name: format!("{name}: state {i} RMSE / sigma"),
                    points: case
                        .checkpoints
                        .iter()
                        .filter_map(|p| {
                            let c = &p.state.coordinates[i];
                            c.rmse
                                .zip(c.predicted_rms_uncertainty)
                                .filter(|(_, s)| *s > 0.0)
                                .map(|(r, s)| [p.epoch_s, r / s])
                        })
                        .collect(),
                });
            }
            for (i, axis) in ["north", "east", "down"].into_iter().enumerate() {
                data.consistency_coverage.push(Trace {
                    name: format!("{name}: car attitude {axis} 95% coverage"),
                    points: case
                        .checkpoints
                        .iter()
                        .filter_map(|p| {
                            p.car_attitude.coordinates[i]
                                .coverage_95
                                .observed_probability
                                .map(|v| [p.epoch_s, v])
                        })
                        .collect(),
                });
                data.consistency_error_scale.push(Trace {
                    name: format!("{name}: car attitude {axis} RMSE / sigma"),
                    points: case
                        .checkpoints
                        .iter()
                        .filter_map(|p| {
                            let coordinate = &p.car_attitude.coordinates[i];
                            coordinate
                                .rmse
                                .zip(coordinate.predicted_rms_uncertainty)
                                .filter(|(_, sigma)| *sigma > 0.0)
                                .map(|(rmse, sigma)| [p.epoch_s, rmse / sigma])
                        })
                        .collect(),
                });
            }
        }
        let end = self.cases.iter().map(|c| c.duration_s).max().unwrap_or(0) as f64;
        data.consistency_nees.push(Trace {
            name: "Expected NEES / dimension".into(),
            points: vec![[0.0, 1.0], [end, 1.0]],
        });
        data.consistency_coverage.push(Trace {
            name: "Nominal coverage".into(),
            points: vec![[0.0, 0.95], [end, 0.95]],
        });
        data.consistency_error_scale.push(Trace {
            name: "Expected RMSE / sigma".into(),
            points: vec![[0.0, 1.0], [end, 1.0]],
        });
        data
    }
}
fn optional(value: Option<f64>) -> String {
    value.map(|v| format!("{v:.6}")).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_angular_acceleration_matches_physical_gyro_derivative() {
        let mount = quat_from_rpy_deg(MOUNT_DEG[0], MOUNT_DEG[1], MOUNT_DEG[2]);
        // The maneuver joins are C2; use a short enough difference aperture
        // that truncation at the exact stop boundary stays below this bound.
        let dt = 1e-5;
        for scenario in [
            Scenario::Stationary,
            Scenario::FigureEightPitchRoll,
            Scenario::RateTransitions,
        ] {
            for time in [20.0, 120.0, 140.0, 170.0, 350.0, 480.0, 550.0] {
                let before = trajectory(scenario, time - dt, 3.0)
                    .imu([REAR_M, 0.0, 0.0], mount)
                    .unwrap();
                let now = trajectory(scenario, time, 3.0);
                let after = trajectory(scenario, time + dt, 3.0)
                    .imu([REAR_M, 0.0, 0.0], mount)
                    .unwrap();
                let ideal = now.imu([REAR_M, 0.0, 0.0], mount).unwrap();
                let (rate, acceleration) = physical_angular_motion(&now);
                for axis in 0..3 {
                    assert!((rate[axis] - ideal.gyro_sensor_radps[axis]).abs() < 1e-12);
                    let numerical = (after.gyro_sensor_radps[axis]
                        - before.gyro_sensor_radps[axis])
                        / (2.0 * dt);
                    assert!(
                        (acceleration[axis] - numerical).abs() < 2e-8,
                        "{scenario:?}, time {time}, axis {axis}: {acceleration:?} vs {numerical}"
                    );
                }
            }
        }
    }

    #[test]
    fn joint_rate_rejects_startup_before_running_any_cases() {
        for case in ["startup", "all"] {
            let Err(error) = run_campaign(ConsistencyConfig {
                runs: 1,
                cases: vec![case.into()],
                joint_rate_density: Some(1e-4),
                ..ConsistencyConfig::default()
            }) else {
                panic!("startup must not silently select production for a joint rate campaign");
            };
            assert!(
                error
                    .to_string()
                    .contains("does not support the production startup")
            );
        }
    }

    #[test]
    fn quiet_motion_transitions_keep_rigid_body_derivatives_consistent() {
        let dt = 0.001;
        for time in [60.0, 120.0, 133.7, 150.0, 271.2, 450.0, 469.3, 480.0, 550.0] {
            let before = trajectory(Scenario::RateTransitions, time - dt, 3.0);
            let now = trajectory(Scenario::RateTransitions, time, 3.0);
            let after = trajectory(Scenario::RateTransitions, time + dt, 3.0);
            let lever = [REAR_M + 0.7, 0.2, -HEIGHT_M];
            let (a, b, c) = (before.point(lever), now.point(lever), after.point(lever));
            for i in 0..3 {
                assert!(
                    ((c.position_ecef_m[i] - a.position_ecef_m[i]) / (2.0 * dt)
                        - b.velocity_ecef_mps[i])
                        .abs()
                        < 1e-4
                );
                assert!(
                    ((c.velocity_ecef_mps[i] - a.velocity_ecef_mps[i]) / (2.0 * dt)
                        - b.acceleration_ecef_mps2[i])
                        .abs()
                        < 1e-4
                );
                assert!(
                    ((after.angular_rate_car_radps[i] - before.angular_rate_car_radps[i])
                        / (2.0 * dt)
                        - now.angular_accel_car_radps2[i])
                        .abs()
                        < 1e-6
                );
            }
            if !(120.0..480.0).contains(&time) {
                assert_eq!(now.reference.velocity_ecef_mps, [0.0; 3]);
                assert_eq!(now.angular_rate_car_radps, [0.0; 3]);
            }
        }
    }

    #[test]
    fn checkpoint_reports_track_each_population_and_downgrade_missing_coverage() {
        // This deterministic fixture exercises reporting, not Gaussian calibration.
        // Its 475/500 coverage has a Wilson interval inside the engineering range.
        let identity =
            std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
        let mut baseline = ConsistencyAccumulator::new();
        for run in 0..500 {
            baseline
                .observe(&[if run < 475 { 0.5 } else { 3.0 }; 21], &identity)
                .unwrap();
        }
        let good = baseline.summarize();
        assert!(
            good.coordinates.iter().all(|coordinate| {
                coordinate.coverage_95_assessment == CoverageAssessment::Pass
            })
        );
        let derived = |summary: &ConsistencySummary| {
            let mut nees = summary.blocks[2].clone();
            nees.group = "car_attitude_fixed_ned";
            CarAttitudeSummary {
                attempted_runs: summary.attempted_runs,
                valid_runs: summary.valid_runs,
                failed_runs: summary.failed_runs,
                coordinates: std::array::from_fn(|i| {
                    let mut coordinate = summary.coordinates[6 + i].clone();
                    coordinate.group = "car_attitude_fixed_ned";
                    coordinate
                }),
                nees,
            }
        };
        let mut failed = baseline.clone();
        let mut invalid_covariance = identity;
        invalid_covariance[0][0] = 0.0;
        assert!(failed.observe(&[0.0; 21], &invalid_covariance).is_err());
        let failed = failed.summarize();
        let innovations = || std::array::from_fn(|_| PointwiseNisAccumulator::new(3).summarize());

        // A state scoring failure occurs before the car scoring attempt.
        let state_failure =
            CheckpointReport::new(10.0, 501, failed.clone(), derived(&good), innovations());
        assert_eq!(state_failure.missing_runs, 0);
        assert_eq!(state_failure.car_attitude_missing_runs, 1);
        assert!(
            state_failure
                .car_attitude
                .coordinates
                .iter()
                .all(|coordinate| {
                    coordinate.coverage_95_assessment == CoverageAssessment::Inconclusive
                })
        );

        // A later derived scoring failure does not reduce the full-state population.
        baseline.observe(&[0.0; 21], &identity).unwrap();
        let car_failure = CheckpointReport::new(
            10.0,
            501,
            baseline.summarize(),
            derived(&failed),
            innovations(),
        );
        assert_eq!(car_failure.missing_runs, 0);
        assert_eq!(car_failure.car_attitude_missing_runs, 0);
        assert!(
            car_failure.state.coordinates.iter().all(|coordinate| {
                coordinate.coverage_95_assessment == CoverageAssessment::Pass
            })
        );

        let case = |scenario: Scenario, checkpoint| CaseReport {
            scenario,
            model_contract: "Injected scoring failure for report regression test.",
            duration_s: 10,
            effective_truth_imu_white_intensity: NOMINAL_IMU_WHITE_INTENSITY,
            effective_assumed_imu_white_intensity: NOMINAL_IMU_WHITE_INTENSITY,
            effective_gnss_phase_s: 0.005,
            height_excitation: HeightExcitation {
                sampled_epochs: 20,
                transverse_angular_rate_rms_radps: 0.0,
                height_axis_change_rms: 0.0,
            },
            requested_runs: 501,
            completed_runs: 500,
            failures: vec![RunFailure {
                seed: 501,
                epoch_s: 10.0,
                reason: "injected scoring failure".into(),
            }],
            timing_rejections: 0,
            startup_events: vec![],
            height_learning: vec![],
            joint_rate_checkpoints: vec![],
            rate_acceleration_checkpoints: vec![],
            gyro_innovations: vec![],
            checkpoints: vec![checkpoint],
            innovations: std::array::from_fn(|_| InnovationSummary::default()),
        };
        let report = CampaignReport {
            schema_version: 1,
            settings: ConsistencyConfig {
                runs: 501,
                cases: vec!["stationary".into(), "pitch_roll".into()],
                ..ConsistencyConfig::default()
            },
            known_prior_std: PRIOR_STD,
            truth_mount_rpy_deg: MOUNT_DEG,
            truth_initial_accelerometer_bias_sensor: ACCEL_BIAS,
            truth_initial_gyro_bias_sensor: GYRO_BIAS,
            truth_clock_and_lengths: [DELAY_S, HEIGHT_M, REAR_M],
            truth_nominal_imu_white_intensity: [1e-4, 1e-4, 1e-4, 1e-7, 1e-7, 1e-7],
            gnss_hz: 2.0,
            conventions: "Reporting fixture.",
            statistical_scope: "Reporting fixture.",
            cases: vec![
                case(Scenario::Stationary, state_failure),
                case(Scenario::PitchRoll, car_failure),
            ],
        };
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "fusion_consistency_populations_{}_{}",
            std::process::id(),
            unique
        ));
        report.write(&directory).unwrap();
        let csv = std::fs::read_to_string(directory.join("coordinates.csv")).unwrap();
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(directory.join("report.json")).unwrap())
                .unwrap();
        std::fs::remove_dir_all(directory).unwrap();

        assert_eq!(
            csv.lines().next().unwrap().split(',').nth(6),
            Some("failed_runs")
        );
        let mut row_counts = [0; 4];
        for row in csv.lines().skip(1) {
            let cells: Vec<_> = row.split(',').collect();
            let is_car = cells[3] == "car_attitude_fixed_ned";
            let (index, expected) = match (cells[0], is_car) {
                ("stationary", false) => (0, ["500", "0", "1"]),
                ("stationary", true) => (1, ["500", "1", "0"]),
                ("pitch_roll", false) => (2, ["501", "0", "0"]),
                ("pitch_roll", true) => (3, ["500", "0", "1"]),
                _ => panic!("unexpected report row: {row}"),
            };
            assert_eq!(&cells[4..7], &expected, "{row}");
            assert_eq!(cells[13], if index == 2 { "Pass" } else { "Inconclusive" });
            row_counts[index] += 1;
        }
        assert_eq!(row_counts, [21, 3, 21, 3]);
        let first = &json["cases"][0]["checkpoints"][0];
        assert_eq!(first["missing_runs"], 0);
        assert_eq!(first["car_attitude_missing_runs"], 1);
        let second = &json["cases"][1]["checkpoints"][0];
        assert_eq!(second["state"]["valid_runs"], 501);
        assert_eq!(second["car_attitude"]["valid_runs"], 500);
        assert_eq!(second["car_attitude"]["failed_runs"], 1);
    }

    #[test]
    fn left_rotation_residual_matches_injection_and_quaternion_sign() {
        let truth = truth_state(Scenario::FigureEight, 3.0, 1.0);
        let true_state = NominalState::from_array(truth).unwrap();
        let perturbation = Vector::from_fn(|i, _| {
            if (6..9).contains(&i) || (15..18).contains(&i) {
                0.01 * (i as f32 - 10.0)
            } else {
                0.0
            }
        });
        let mut estimate = true_state.inject(&perturbation).unwrap().to_array();
        for value in &mut estimate[6..10] {
            *value = -*value;
        }
        let error = state_error(&truth, &estimate);
        for i in 6..9 {
            assert!((error[i] + f64::from(perturbation[i])).abs() < 3e-7);
        }
        for i in 15..18 {
            assert!((error[i] + f64::from(perturbation[i])).abs() < 3e-7);
        }
    }
    #[test]
    fn analytic_motion_derivatives_and_angular_rate_are_consistent() {
        for scenario in [
            Scenario::AccelBrake,
            Scenario::LeftTurn,
            Scenario::RightTurn,
            Scenario::FigureEight,
            Scenario::FigureEightPitchRoll,
            Scenario::PitchRoll,
            Scenario::Startup,
        ] {
            let t = 8.1;
            let dt = 0.002;
            let before = trajectory(scenario, t - dt, 1.0).point([REAR_M, 0.0, 0.0]);
            let now = trajectory(scenario, t, 1.0).point([REAR_M, 0.0, 0.0]);
            let after = trajectory(scenario, t + dt, 1.0).point([REAR_M, 0.0, 0.0]);
            for i in 0..3 {
                assert!(
                    ((after.position_ecef_m[i] - before.position_ecef_m[i]) / (2.0 * dt)
                        - now.velocity_ecef_mps[i])
                        .abs()
                        < 2e-5,
                    "{scenario:?} velocity axis {i}"
                );
                assert!(
                    ((after.velocity_ecef_mps[i] - before.velocity_ecef_mps[i]) / (2.0 * dt)
                        - now.acceleration_ecef_mps2[i])
                        .abs()
                        < 2e-5,
                    "{scenario:?} acceleration axis {i}"
                );
            }
        }
    }

    #[test]
    fn noise_family_controls_preserve_draws_and_continuous_intensity() {
        let ideal = ImuInput {
            specific_force: Vector3::new(0.0, 0.0, 0.0),
            angular_rate: Vector3::new(0.0, 0.0, 0.0),
        };
        for hz in [50, 100, 200] {
            let dt = 1.0 / f64::from(hz);
            let mut all_rng = StdRng::seed_from_u64(12_345);
            let all = add_imu_noise(ideal, dt, [2.0; 6], [0.0; 3], [0.0; 3], &mut all_rng);
            let next_draw = all_rng.random::<u64>();
            for family in [
                ImuWhiteNoiseFamily::Both,
                ImuWhiteNoiseFamily::GyroOnly,
                ImuWhiteNoiseFamily::AccelerometerOnly,
            ] {
                let settings = ConsistencyConfig {
                    imu_hz: hz,
                    imu_white_noise_family: family,
                    physical_imu_noise_scale: 2.0,
                    assumed_imu_noise_scale: 2.0,
                    ..ConsistencyConfig::default()
                };
                let truth_q = family.intensity(settings.physical_imu_scale(Scenario::FigureEight));
                let assumed_q = filter_config(Scenario::FigureEight, &settings)
                    .unwrap()
                    .noise
                    .imu
                    .intensity();
                let scales = family.scales(2.0);
                let mut rng = StdRng::seed_from_u64(12_345);
                let sample = add_imu_noise(ideal, dt, scales, [0.0; 3], [0.0; 3], &mut rng);
                assert_eq!(rng.random::<u64>(), next_draw);
                for axis in 0..3 {
                    assert_eq!(
                        sample.specific_force[axis],
                        if scales[axis] == 0.0 {
                            0.0
                        } else {
                            all.specific_force[axis]
                        }
                    );
                    assert_eq!(
                        sample.angular_rate[axis],
                        if scales[axis + 3] == 0.0 {
                            0.0
                        } else {
                            all.angular_rate[axis]
                        }
                    );
                }
                for i in 0..6 {
                    assert!((f64::from(assumed_q[(i, i)]) - truth_q[i]).abs() <= 2e-7 * truth_q[i]);
                    // Continuous intensity, not its aperture variance, is rate invariant.
                    assert_eq!(
                        truth_q[i],
                        NOMINAL_IMU_WHITE_INTENSITY[i] * scales[i].powi(2)
                    );
                }
            }
            let mut rng = StdRng::seed_from_u64(12_345);
            for axis in 0..3 {
                let accel = gaussian(&mut rng) * (4e-4 / dt).sqrt();
                let gyro = gaussian(&mut rng) * (4e-7 / dt).sqrt();
                assert!((f64::from(all.specific_force[axis]) - accel).abs() < 3e-8);
                assert!((f64::from(all.angular_rate[axis]) - gyro).abs() < 1e-9);
            }
        }
        let defaults = ConsistencyConfig::default();
        assert_eq!(defaults.physical_imu_scale(Scenario::FigureEight), 1.0);
        assert_eq!(defaults.physical_imu_scale(Scenario::UnderstatedImu), 2.0);
    }

    #[test]
    fn tilted_figure_eight_preserves_translation_and_has_consistent_angular_motion() {
        let dt = 0.001;
        for t in [8.1, 17.3, 49.7] {
            let planar = trajectory(Scenario::FigureEight, t, 1.0);
            let zero_tilt = trajectory(Scenario::FigureEightPitchRoll, t, 0.0);
            assert_eq!(planar, zero_tilt);
            for scale in [1.0, 3.0] {
                let before = trajectory(Scenario::FigureEightPitchRoll, t - dt, scale);
                let now = trajectory(Scenario::FigureEightPitchRoll, t, scale);
                let after = trajectory(Scenario::FigureEightPitchRoll, t + dt, scale);
                assert_eq!(now.reference, planar.reference);
                let [x, y, z] = now.angular_rate_car_radps;
                let skew = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
                for i in 0..3 {
                    let alpha = (after.angular_rate_car_radps[i]
                        - before.angular_rate_car_radps[i])
                        / (2.0 * dt);
                    assert!((alpha - now.angular_accel_car_radps2[i]).abs() < 1e-7);
                    for j in 0..3 {
                        let derivative =
                            (after.car_to_ecef[i][j] - before.car_to_ecef[i][j]) / (2.0 * dt);
                        let expected: f64 =
                            (0..3).map(|k| now.car_to_ecef[i][k] * skew[k][j]).sum();
                        assert!((derivative - expected).abs() < 1e-7);
                    }
                }
                let offset = [REAR_M + 0.7, 0.2, -HEIGHT_M];
                let b = before.point(offset);
                let n = now.point(offset);
                let a = after.point(offset);
                for i in 0..3 {
                    assert!(
                        ((a.position_ecef_m[i] - b.position_ecef_m[i]) / (2.0 * dt)
                            - n.velocity_ecef_mps[i])
                            .abs()
                            < 1e-4
                    );
                    assert!(
                        ((a.velocity_ecef_mps[i] - b.velocity_ecef_mps[i]) / (2.0 * dt)
                            - n.acceleration_ecef_mps2[i])
                            .abs()
                            < 1e-4
                    );
                }
            }
        }
        let settings = ConsistencyConfig::default();
        let planar = height_excitation(Scenario::FigureEight, &settings);
        let tilted = height_excitation(Scenario::FigureEightPitchRoll, &settings);
        assert_eq!(planar.sampled_epochs, 120);
        assert_eq!(planar.transverse_angular_rate_rms_radps, 0.0);
        assert!(planar.height_axis_change_rms < 1e-12);
        assert!(tilted.transverse_angular_rate_rms_radps > 0.01);
        assert!(tilted.height_axis_change_rms > 0.05);
    }

    #[test]
    fn common_phase_and_duration_controls_are_explicit_and_validated() {
        for hz in [50, 100, 200] {
            let settings = ConsistencyConfig {
                imu_hz: hz,
                gnss_phase_s: Some(0.0025),
                duration_s: Some(600),
                ..ConsistencyConfig::default()
            };
            assert_eq!(0.5 - settings.gnss_phase(), 0.4975);
            assert_eq!(
                settings.scenario_duration(Scenario::FigureEightPitchRoll),
                600
            );
            for phase in [0.0, -0.001, 1.0 / f64::from(hz), f64::NAN] {
                let invalid = ConsistencyConfig {
                    gnss_phase_s: Some(phase),
                    ..settings.clone()
                };
                assert!(run_campaign(invalid).is_err());
            }
        }
        let invalid = ConsistencyConfig {
            duration_s: Some(0),
            ..ConsistencyConfig::default()
        };
        assert!(run_campaign(invalid).is_err());
    }

    #[test]
    fn position_only_keeps_receiver_draws_and_selects_unavailable_velocity() {
        let complete = ConsistencyConfig::default();
        let position_only = ConsistencyConfig {
            use_gnss_velocity: false,
            ..complete.clone()
        };
        let mut complete_rng = StdRng::seed_from_u64(234);
        let mut position_rng = StdRng::seed_from_u64(234);
        let mut complete_errors = [0.0; 6];
        let mut position_errors = [0.0; 6];
        for epoch in [0.495, 0.995] {
            let full = gnss_observation(
                Scenario::GnssCorrelated,
                epoch,
                &complete,
                &mut complete_rng,
                &mut complete_errors,
            )
            .unwrap();
            let position = gnss_observation(
                Scenario::GnssCorrelated,
                epoch,
                &position_only,
                &mut position_rng,
                &mut position_errors,
            )
            .unwrap();
            assert_eq!(full.velocity_projection, VelocityProjection::Ecef);
            assert_eq!(
                position.velocity_projection,
                VelocityProjection::Unavailable
            );
            assert_eq!(full.position_e, position.position_e);
            assert_eq!(full.velocity_e, position.velocity_e);
            assert_eq!(
                full.covariance.covariance(),
                position.covariance.covariance()
            );
            assert_eq!(complete_errors, position_errors);
        }
        assert_eq!(complete_rng.random::<u64>(), position_rng.random::<u64>());
    }

    #[test]
    fn short_campaign_retains_seeded_height_endpoints_and_effective_model() {
        let report = run_campaign(ConsistencyConfig {
            runs: 2,
            first_seed: 20_001,
            imu_hz: 50,
            imu_white_noise_family: ImuWhiteNoiseFamily::GyroOnly,
            physical_imu_noise_scale: 2.0,
            assumed_imu_noise_scale: 2.0,
            use_gnss_velocity: false,
            gnss_phase_s: Some(0.0025),
            duration_s: Some(2),
            estimate_antenna_height: false,
            cases: vec!["figure_eight_pitch_roll".into()],
            ..ConsistencyConfig::default()
        })
        .unwrap();
        let case = &report.cases[0];
        assert_eq!(case.completed_runs, 2, "{:?}", case.failures);
        assert_eq!(case.duration_s, 2);
        assert_eq!(case.effective_gnss_phase_s, 0.0025);
        assert_eq!(
            case.effective_truth_imu_white_intensity,
            [0.0, 0.0, 0.0, 4e-7, 4e-7, 4e-7]
        );
        assert_eq!(
            case.effective_assumed_imu_white_intensity,
            case.effective_truth_imu_white_intensity
        );
        assert_eq!(case.height_learning.len(), 2);
        assert_eq!(case.innovations[1].present, 0);
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["settings"]["use_gnss_velocity"], false);
        assert!(
            report
                .summary()
                .contains("Diagnostic receiver selection: GNSS position only")
        );
        for (index, trial) in case.height_learning.iter().enumerate() {
            assert_eq!(trial.seed, 20_001 + index as u64);
            assert!(trial.completed);
            let initial = trial.initial.unwrap();
            let final_state = trial.final_state.unwrap();
            assert_eq!(initial.epoch_s, 0.0);
            assert_eq!(final_state.epoch_s, 2.0);
            assert_eq!(initial.error_m, final_state.error_m);
            assert!((initial.variance_m2 - final_state.variance_m2).abs() < 1e-7);
        }
    }
}
