//! Reproducible covariance campaigns using the production navigation filter.
//! Truth comes from independent f64 rigid-body kinematics. Each fixed checkpoint
//! has at most one sample per seed; trajectory samples are not independent runs.

use super::consistency_stats::{
    AugmentedNhcAccumulator, AugmentedNhcSummary, ConsistencyAccumulator, ConsistencySummary,
    CoverageAssessment, PointwiseNisAccumulator, PointwiseNisSummary,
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
    ConstraintValidity, FilterConfig, GaussMarkovNhcConfig, GnssObservation, ImuInterval,
    InnovationGates, MeasurementCovariance, NavigationFilter, NavigationSnapshot, NominalState,
    Observations, SpectralDensity, StepReport, VelocityProjection,
};
use serde::Serialize;
use stack_algebra::robotics::Vector3;
use stack_algebra::{Matrix, Quaternion, Vector};
use std::num::NonZeroU16;
use std::path::Path;

#[path = "consistency_attitude.rs"]
mod attitude;
use attitude::CarAttitudeAccumulator;
#[path = "consistency_colored_nhc.rs"]
mod colored_nhc;
#[path = "consistency_nhc.rs"]
mod nhc;
#[path = "consistency_startup.rs"]
mod startup;
pub use attitude::CarAttitudeSummary;
use colored_nhc::ColoredNhcTruth;
pub use nhc::NhcWeightSummary;
use nhc::{AdaptiveNhc, NhcWeightAccumulator};
pub use startup::StartupEvents;

const ANCHOR: [f64; 3] = [0.7609635538695277, -1.3861365585282964, 120.0];
const MOUNT_DEG: [f64; 3] = [5.0, -4.0, 12.0];
const HEIGHT_M: f64 = 1.4;
const REAR_M: f64 = 1.5;
const DELAY_S: f64 = 0.002;
const ACCEL_BIAS: [f64; 3] = [0.02, -0.03, 0.01];
const GYRO_BIAS: [f64; 3] = [0.0005, -0.0003, 0.0002];
const PRIOR_STD: [f64; 21] = [
    1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.003, 0.003, 0.005, 0.02, 0.02, 0.02, 0.0003, 0.0003, 0.0003,
    0.02, 0.02, 0.02, 0.0005, 0.2, 0.3,
];

/// Noise scales multiply assumed standard deviations, not the physical truth.
#[derive(Clone, Debug, Serialize)]
pub struct ConsistencyConfig {
    pub runs: usize,
    pub first_seed: u64,
    pub imu_hz: u16,
    pub covariance_stride: u16,
    pub pseudo_stride: u16,
    pub assumed_imu_noise_scale: f64,
    pub assumed_gnss_noise_scale: f64,
    /// Scale true and assumed gyro white-noise standard deviation together.
    pub gyro_white_noise_scale: f64,
    /// Scale assumed lateral and vertical NHC standard deviations independently.
    pub assumed_rear_axle_noise_scale: [f64; 2],
    /// Experimental motion-conditioned intensity, enabled independently per axis.
    pub adaptive_rear_axle: [bool; 2],
    /// Assumed correlation times for persistent lateral slip and pitch mismatch.
    pub adaptive_rear_axle_correlation_s: [f64; 2],
    pub gauss_markov_nhc: Option<GaussMarkovNhcSettings>,
    /// Withhold NHC while retaining otherwise applicable gyro-turn observations.
    pub disable_rear_axle: bool,
    /// A considered height retains its prior uncertainty and cross-covariance.
    pub estimate_antenna_height: bool,
    /// A considered rear distance retains its installation prior uncertainty.
    pub estimate_rear_axle_distance: bool,
    pub cases: Vec<String>,
}
impl Default for ConsistencyConfig {
    fn default() -> Self {
        Self {
            runs: 100,
            first_seed: 1,
            imu_hz: 100,
            covariance_stride: 1,
            pseudo_stride: 10,
            assumed_imu_noise_scale: 1.0,
            assumed_gnss_noise_scale: 1.0,
            gyro_white_noise_scale: 1.0,
            assumed_rear_axle_noise_scale: [1.0; 2],
            adaptive_rear_axle: [false; 2],
            adaptive_rear_axle_correlation_s: nhc::DEFAULT_PERSISTENT_CORRELATION_S,
            gauss_markov_nhc: None,
            disable_rear_axle: false,
            estimate_antenna_height: true,
            estimate_rear_axle_distance: true,
            cases: vec![
                "stationary".into(),
                "accel_brake".into(),
                "figure_eight".into(),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct GaussMarkovNhcSettings {
    pub stationary_std_mps: [f32; 2],
    pub correlation_time_s: [f32; 2],
    /// Independent white remainder averaged over a 0.1 s reference interval.
    pub white_std_mps: f32,
    pub fixed_white_intensity: bool,
    pub independent_distance_sensitivity: bool,
    pub conditional_mount_sensitivity: bool,
    pub transport_residual_error: bool,
    pub transport_velocity_error: bool,
    pub transport_mount_speed_error: bool,
    pub stable_rate_fit: bool,
    pub physical_speed_forecast: bool,
    pub historical_rate_fit: bool,
}

impl Default for GaussMarkovNhcSettings {
    fn default() -> Self {
        Self {
            stationary_std_mps: [0.2, 0.1],
            correlation_time_s: [10., 5.],
            white_std_mps: 0.01,
            fixed_white_intensity: true,
            independent_distance_sensitivity: true,
            conditional_mount_sensitivity: true,
            transport_residual_error: true,
            transport_velocity_error: true,
            transport_mount_speed_error: true,
            stable_rate_fit: true,
            physical_speed_forecast: true,
            historical_rate_fit: true,
        }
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
    #[serde(rename = "outage_120")]
    Outage120,
    PitchRoll,
    VehicleConstraints,
    StraightConstraints,
    OutageConstraints,
    GnssColored,
    GnssCorrelated,
    BiasRandomWalk,
    BiasGaussMarkov,
    UnderstatedImu,
    Slip,
    SlipQualified,
    MildSlip,
    TurnSlip,
    Heave,
    PitchMismatch,
    TurnSlipHeave,
    ColoredNhc,
    ColoredNhcOutage,
    GradedRoad,
    GradedRoadOutage,
    BumpyRoad,
    BumpyRoadOutage,
    Startup,
}
impl Scenario {
    pub const ALL: [Self; 30] = [
        Self::Propagation,
        Self::Stationary,
        Self::AccelBrake,
        Self::LeftTurn,
        Self::RightTurn,
        Self::FigureEight,
        Self::Outage120,
        Self::PitchRoll,
        Self::VehicleConstraints,
        Self::StraightConstraints,
        Self::OutageConstraints,
        Self::GnssColored,
        Self::GnssCorrelated,
        Self::BiasRandomWalk,
        Self::BiasGaussMarkov,
        Self::UnderstatedImu,
        Self::Slip,
        Self::SlipQualified,
        Self::MildSlip,
        Self::TurnSlip,
        Self::Heave,
        Self::PitchMismatch,
        Self::TurnSlipHeave,
        Self::ColoredNhc,
        Self::ColoredNhcOutage,
        Self::GradedRoad,
        Self::GradedRoadOutage,
        Self::BumpyRoad,
        Self::BumpyRoadOutage,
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
            Self::Outage120 => "outage_120",
            Self::PitchRoll => "pitch_roll",
            Self::VehicleConstraints => "vehicle_constraints",
            Self::StraightConstraints => "straight_constraints",
            Self::OutageConstraints => "outage_constraints",
            Self::GnssColored => "gnss_colored",
            Self::GnssCorrelated => "gnss_correlated",
            Self::BiasRandomWalk => "bias_random_walk",
            Self::BiasGaussMarkov => "bias_gauss_markov",
            Self::UnderstatedImu => "understated_imu",
            Self::Slip => "slip",
            Self::SlipQualified => "slip_qualified",
            Self::MildSlip => "mild_slip",
            Self::TurnSlip => "turn_slip",
            Self::Heave => "heave",
            Self::PitchMismatch => "pitch_mismatch",
            Self::TurnSlipHeave => "turn_slip_heave",
            Self::ColoredNhc => "colored_nhc",
            Self::ColoredNhcOutage => "colored_nhc_outage",
            Self::GradedRoad => "graded_road",
            Self::GradedRoadOutage => "graded_road_outage",
            Self::BumpyRoad => "bumpy_road",
            Self::BumpyRoadOutage => "bumpy_road_outage",
            Self::Startup => "startup",
        }
    }
    fn duration_s(self) -> u16 {
        match self {
            Self::Propagation | Self::Stationary => 30,
            Self::Outage120
            | Self::OutageConstraints
            | Self::ColoredNhcOutage
            | Self::GradedRoadOutage
            | Self::BumpyRoadOutage => 170,
            Self::Startup => 90,
            _ => 60,
        }
    }
    fn contract(self) -> &'static str {
        match self {
            Self::VehicleConstraints => {
                "Known Gaussian prior; exact planar constraints with positive deployment residual noise. Conservative residual model, not a matched chi-square null."
            }
            Self::StraightConstraints => {
                "Exact rolling constraints with straight acceleration and braking; no direct rear-distance excitation and gyro-turn observations withheld."
            }
            Self::OutageConstraints => {
                "Exact rolling figure eight with GNSS withheld from 30 to 150 seconds and vehicle constraints active."
            }
            Self::Slip => {
                "Deliberate mismatch: seven-degree body lateral slip; rear-axle constraint enabled unless withheld by configuration; production gates active."
            }
            Self::SlipQualified => {
                "Same physical sideslip as slip, with invalid vehicle pseudo observations withheld through ConstraintValidity. This tests a caller-supplied validity decision, not automatic slip detection."
            }
            Self::MildSlip => {
                "One-degree persistent body sideslip on the figure eight, nominal NHC and gyro-turn enabled unless NHC is withheld by configuration; production gates active."
            }
            Self::TurnSlip => {
                "Actual rear-axle point has yaw-correlated lateral slip v_y = 0.4 m times yaw rate, equivalent to a zero-lateral-velocity point 0.4 m farther rearward. Nominal NHC and gyro-turn enabled unless NHC is withheld; production gates active."
            }
            Self::Heave => {
                "Four-centimetre sinusoidal vertical chassis motion at 0.83 Hz, nominal lateral/vertical NHC and gyro-turn enabled unless NHC is withheld by configuration; production gates active."
            }
            Self::PitchMismatch => {
                "Two-degree chassis pitch relative to the planar path tangent, causing persistent vertical NHC residual. Transverse angular-rate constraint withheld because the body is pitched relative to the turn axis."
            }
            Self::TurnSlipHeave => {
                "Yaw-correlated lateral slip equivalent to a 0.4 m point displacement combined with four-centimetre, 0.83 Hz chassis heave; production gates active."
            }
            Self::ColoredNhc | Self::ColoredNhcOutage => {
                "Stationary independent OU lateral/vertical rear-point velocities (0.2/0.1 m/s, 10/5 s). Sensor motion is generated from the resulting physical trajectory; gyro-turn constraints withheld to isolate NHC. The outage variant withholds GNSS from 30 to 150 seconds."
            }
            Self::GradedRoad | Self::GradedRoadOutage => {
                "3D rolling motion on varying road grades and bank angles, with tangent-aligned pitch and the matched lateral/vertical OU residual. Legitimate roll/pitch rates are unrestrained. The outage variant withholds GNSS from 30 to 150 seconds."
            }
            Self::BumpyRoad | Self::BumpyRoadOutage => {
                "Graded and banked 3D road motion with the matched OU residual plus occasional physical 4–6 cm chassis heave and transient pitch/roll responses. Transverse gyro-turn constraints withheld. The outage variant withholds GNSS from 30 to 150 seconds."
            }
            Self::GnssColored => {
                "Deliberate mismatch: stationary AR(1) receiver errors with 5 s correlation time; reported per-fix covariance is correct, independence assumption is false."
            }
            Self::UnderstatedImu => {
                "Physical IMU white-noise standard deviation is twice the nominal baseline. The noise is matched when assumed_imu_noise_scale is 2; the default scale of 1 deliberately understates it."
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
        matches!(
            self,
            Self::VehicleConstraints
                | Self::StraightConstraints
                | Self::OutageConstraints
                | Self::Slip
                | Self::MildSlip
                | Self::TurnSlip
                | Self::Heave
                | Self::PitchMismatch
                | Self::TurnSlipHeave
                | Self::ColoredNhc
                | Self::ColoredNhcOutage
                | Self::GradedRoad
                | Self::GradedRoadOutage
                | Self::BumpyRoad
                | Self::BumpyRoadOutage
        )
    }
    fn colored_rear_velocity(self) -> bool {
        matches!(
            self,
            Self::ColoredNhc
                | Self::ColoredNhcOutage
                | Self::GradedRoad
                | Self::GradedRoadOutage
                | Self::BumpyRoad
                | Self::BumpyRoadOutage
        )
    }
    fn gnss_visible(self, t: f64) -> bool {
        !(matches!(self, Self::Propagation)
            || matches!(
                self,
                Self::Outage120
                    | Self::OutageConstraints
                    | Self::ColoredNhcOutage
                    | Self::GradedRoadOutage
                    | Self::BumpyRoadOutage
            ) && (30.0..150.0).contains(&t))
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
    pub requested_runs: usize,
    pub completed_runs: usize,
    pub failures: Vec<RunFailure>,
    pub timing_rejections: usize,
    pub startup_events: Vec<SeededStartupEvents>,
    pub checkpoints: Vec<CheckpointReport>,
    pub innovations: [InnovationSummary; 4],
    pub nhc_weights: Option<NhcWeightSummary>,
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
    pub augmented_nhc: Option<AugmentedNhcSummary>,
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
            augmented_nhc: None,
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
            mean_dimension_normalized_nis: (self.count > 0).then_some(self.nis / self.count as f64),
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
            && config.assumed_gnss_noise_scale > 0.0
            && config.gyro_white_noise_scale.is_finite()
            && config.gyro_white_noise_scale > 0.0
            && config
                .assumed_rear_axle_noise_scale
                .iter()
                .all(|s| s.is_finite() && *s > 0.0),
        "assumed noise scales must be finite and positive"
    );
    ensure!(!config.cases.is_empty(), "select at least one case");
    ensure!(
        config
            .adaptive_rear_axle_correlation_s
            .iter()
            .all(|t| (*t as f32).is_finite() && *t > 0.),
        "adaptive NHC correlation times must be finite and positive"
    );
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
        !config.adaptive_rear_axle.iter().any(|enabled| *enabled)
            || !selected
                .iter()
                .any(|scenario| matches!(scenario, Scenario::Startup)),
        "adaptive NHC is currently a known-prior core experiment; select cases other than startup"
    );
    if let Some(gm) = config.gauss_markov_nhc {
        ensure!(
            config.pseudo_stride > 1
                || (!gm.independent_distance_sensitivity && !gm.conditional_mount_sensitivity),
            "conditional Gauss-Markov geometry requires pseudo stride > 1 for disjoint gyro apertures"
        );
        ensure!(
            !selected
                .iter()
                .any(|scenario| matches!(scenario, Scenario::Startup)),
            "Gauss-Markov NHC is a known-prior core experiment; select cases other than startup"
        );
        ensure!(
            !config.adaptive_rear_axle.iter().any(|enabled| *enabled),
            "select Gauss-Markov NHC or adaptive white NHC weighting"
        );
        ensure!(
            gm.stationary_std_mps
                .iter()
                .chain(&gm.correlation_time_s)
                .all(|x| x.is_finite() && *x > 0.)
                && gm.white_std_mps.is_finite()
                && gm.white_std_mps >= 0.,
            "invalid Gauss-Markov NHC parameters"
        );
    }
    ensure!(
        config.gyro_white_noise_scale == 1.0
            || !selected
                .iter()
                .any(|scenario| matches!(scenario, Scenario::Startup)),
        "matched gyro scaling is a known-prior core experiment"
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
    let gyro_intensity = 1e-7 * config.gyro_white_noise_scale.powi(2);
    Ok(CampaignReport {
        schema_version: 1,
        settings: config,
        known_prior_std: PRIOR_STD,
        truth_mount_rpy_deg: MOUNT_DEG,
        truth_initial_accelerometer_bias_sensor: ACCEL_BIAS,
        truth_initial_gyro_bias_sensor: GYRO_BIAS,
        truth_clock_and_lengths: [DELAY_S, HEIGHT_M, REAR_M],
        truth_nominal_imu_white_intensity: [
            1e-4,
            1e-4,
            1e-4,
            gyro_intensity,
            gyro_intensity,
            gyro_intensity,
        ],
        gnss_hz: 2.0,
        conventions: "21 true-minus-estimate errors: ECEF position/velocity, Log(C_es,true C_es,est^T) in ECEF, negative physical accelerometer/gyro bias in sensor axes, Log(C_cs,true C_cs,est^T) in car axes, receiver timestamp offset, antenna height, rear distance. Covariance is after injection/reset at the same epoch.",
        statistical_scope: "Each checkpoint has at most one sample per independent seed. Intervals are pointwise, not suite-wide. Missing/failed runs are explicit; successful subsets cannot establish unconditional consistency. The 92–98% engineering coverage tolerance is a study criterion, not a universal filter guarantee.",
        cases,
    })
}

fn filter_config(scenario: Scenario, settings: &ConsistencyConfig) -> Result<FilterConfig> {
    let mut config = sensor_fusion::Config::default().filter;
    let scale = settings.assumed_imu_noise_scale;
    let gyro_intensity = 1e-7 * settings.gyro_white_noise_scale.powi(2);
    config.calibration.antenna_height = settings.estimate_antenna_height;
    config.calibration.rear_axle_distance = settings.estimate_rear_axle_distance;
    config.noise.imu = SpectralDensity::diagonal(Vector::from_array(
        [
            1e-4,
            1e-4,
            1e-4,
            gyro_intensity,
            gyro_intensity,
            gyro_intensity,
        ]
        .map(|q| (q * scale * scale) as f32),
    ))
    .map_err(|e| anyhow!("IMU Q: {e:?}"))?;
    let [y, z] = settings.assumed_rear_axle_noise_scale.map(|s| s as f32);
    let scale = Matrix::from_rows([[y, 0.], [0., z]]);
    config.noise.rear_axle =
        SpectralDensity::correlated(scale * config.noise.rear_axle.intensity() * scale)
            .map_err(|e| anyhow!("rear-axle R: {e:?}"))?;
    if let Some(gm) = settings.gauss_markov_nhc {
        let represented = f32::from(settings.pseudo_stride) / f32::from(settings.imu_hz);
        let white_interval = if gm.fixed_white_intensity {
            0.1
        } else {
            represented
        };
        config.noise.rear_axle = SpectralDensity::diagonal(Vector::from_array(
            [gm.white_std_mps.powi(2) * white_interval; 2],
        ))
        .map_err(|e| anyhow!("Gauss-Markov white rear-axle R: {e:?}"))?;
    }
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
        Scenario::Slip
            | Scenario::SlipQualified
            | Scenario::MildSlip
            | Scenario::TurnSlip
            | Scenario::Heave
            | Scenario::PitchMismatch
            | Scenario::TurnSlipHeave
            | Scenario::BumpyRoad
            | Scenario::BumpyRoadOutage
            | Scenario::Startup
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
    let duration = scenario.duration_s();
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
    let mut augmented_accumulators: Vec<_> = epochs
        .iter()
        .map(|_| AugmentedNhcAccumulator::default())
        .collect();
    let mut checkpoint_nis: Vec<_> = epochs
        .iter()
        .map(|_| [3, 3, 2, 2].map(PointwiseNisAccumulator::new))
        .collect();
    let mut innovations: [InnovationAccumulator; 4] = std::array::from_fn(|_| Default::default());
    let mut nhc_weights = NhcWeightAccumulator::default();
    let mut failures = Vec::new();
    let mut timing_rejections = 0;
    let mut completed = 0;
    let mut startup_events = Vec::new();
    let config = filter_config(scenario, settings)?;
    let samples = ideal_inputs(scenario, settings.imu_hz)?;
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
            run_known_prior(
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
                &mut nhc_weights,
                &mut augmented_accumulators,
                seed,
                &mut rng,
            )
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
        requested_runs: settings.runs,
        completed_runs: completed,
        failures,
        timing_rejections,
        startup_events,
        checkpoints: epochs
            .iter()
            .zip(accumulators)
            .zip(checkpoint_nis)
            .zip(car_accumulators)
            .zip(augmented_accumulators)
            .map(|((((epoch, acc), nis), car), augmented)| {
                let mut report = CheckpointReport::new(
                    f64::from(*epoch),
                    settings.runs,
                    acc.summarize(),
                    car.summarize(),
                    nis.map(|n| n.summarize()),
                );
                report.augmented_nhc = augmented.summarize();
                report
            })
            .collect(),
        innovations: std::array::from_fn(|i| innovations[i].finish(block_names[i])),
        nhc_weights: nhc_weights.summarize(),
    })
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
    nhc_weights: &mut NhcWeightAccumulator,
    augmented_accumulators: &mut [AugmentedNhcAccumulator],
    seed: u64,
    rng: &mut StdRng,
) -> std::result::Result<(), (f64, String)> {
    let mut colored = scenario
        .colored_rear_velocity()
        .then(|| ColoredNhcTruth::new(seed));
    let initial_motion = colored.as_ref().map_or_else(
        || trajectory(scenario, 0.),
        |colored| colored.initial(scenario),
    );
    let initial_truth = truth_from_motion(initial_motion);
    let true_state =
        NominalState::from_array(initial_truth).map_err(|e| (0.0, format!("truth: {e:?}")))?;
    let perturbation = Vector::from_fn(|i, _| (-PRIOR_STD[i] * gaussian(rng)) as f32);
    let nominal = true_state
        .inject(&perturbation)
        .map_err(|e| (0.0, format!("initial perturbation: {e:?}")))?;
    let prior = Udu::from_diagonal(Vector::from_array(PRIOR_STD.map(|s| (s * s) as f32)))
        .map_err(|e| (0.0, format!("prior: {e:?}")))?;
    let mut filter = if let Some(gm) = settings.gauss_markov_nhc {
        NavigationFilter::new_gauss_markov_nhc(
            config,
            nominal,
            prior,
            0.0,
            GaussMarkovNhcConfig {
                stationary_std_mps: gm.stationary_std_mps,
                correlation_time_s: gm.correlation_time_s,
                independent_distance_sensitivity: gm.independent_distance_sensitivity,
                conditional_mount_sensitivity: gm.conditional_mount_sensitivity,
                transport_residual_error: gm.transport_residual_error,
                transport_velocity_error: gm.transport_velocity_error,
                transport_mount_speed_error: gm.transport_mount_speed_error,
                stable_rate_fit: gm.stable_rate_fit,
                physical_speed_forecast: gm.physical_speed_forecast,
                historical_rate_fit: gm.historical_rate_fit,
            },
        )
    } else {
        NavigationFilter::new(config, nominal, prior, 0.0)
    }
    .map_err(|e| (0.0, format!("construction: {e:?}")))?;
    let adaptive_enabled = settings.adaptive_rear_axle.iter().any(|enabled| *enabled);
    let mut adaptive = AdaptiveNhc::new(
        &nominal,
        settings.adaptive_rear_axle_correlation_s.map(|t| t as f32),
    );
    let snapshot = filter
        .snapshot()
        .map_err(|e| (0.0, format!("snapshot: {e:?}")))?;
    score(&snapshot, &initial_truth, &mut accumulators[0]).map_err(|e| (0.0, e.to_string()))?;
    car_accumulators[0]
        .observe(&snapshot, &initial_truth)
        .map_err(|e| (0.0, format!("car attitude: {e}")))?;
    score_augmented(
        &filter,
        &snapshot,
        &initial_truth,
        initial_motion,
        &mut augmented_accumulators[0],
    )
    .map_err(|e| (0., e.to_string()))?;
    let mut next_checkpoint = 1;
    let dt = 1.0 / f64::from(settings.imu_hz);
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
        let actual_scale = if matches!(scenario, Scenario::UnderstatedImu) {
            2.0
        } else {
            1.0
        };
        let colored_nodes = colored
            .as_mut()
            .map(|colored| colored.advance(scenario, start, dt));
        let mut input = if let Some(nodes) = colored_nodes {
            imu_mean(nodes).map_err(|e| (end, e.to_string()))?
        } else {
            *ideal
        };
        for axis in 0..3 {
            input.specific_force[axis] +=
                (accel_bias[i].mean[axis] + gaussian(rng) * 0.01 / dt.sqrt() * actual_scale) as f32;
            input.angular_rate[axis] += (gyro_bias[i].mean[axis]
                + gaussian(rng) * 1e-7_f64.sqrt() / dt.sqrt()
                    * actual_scale
                    * settings.gyro_white_noise_scale)
                as f32;
        }
        let physical_fix_time = (start + end) * 0.5;
        let gnss = if (i + 1) % (usize::from(settings.imu_hz) / 2) == 0 {
            let motion = colored_nodes
                .map_or_else(|| trajectory(scenario, physical_fix_time), |nodes| nodes[1]);
            let fix = gnss_observation_from_motion(
                scenario,
                physical_fix_time,
                motion,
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
        let interval = ImuInterval {
            start_s: start,
            end_s: end,
            input,
        };
        let observations = Observations {
            gnss,
            constraints: ConstraintValidity {
                rear_axle: active && !settings.disable_rear_axle,
                gyro_turn: active
                    && !matches!(
                        scenario,
                        Scenario::PitchMismatch | Scenario::StraightConstraints
                    )
                    && !scenario.colored_rear_velocity(),
            },
        };
        let opportunity = observations.constraints.rear_axle
            && (i + 1).is_multiple_of(usize::from(settings.pseudo_stride));
        let intensity = adaptive.intensity(config.noise.rear_axle, settings.adaptive_rear_axle);
        // Decide the current weight using completed apertures only. This input
        // updates the motion estimate for the following opportunity.
        if adaptive_enabled && observations.constraints.rear_axle {
            adaptive.observe(filter.state(), input, dt as f32);
        }
        if opportunity {
            nhc_weights.observe(intensity, dt as f32 * f32::from(settings.pseudo_stride));
        }
        let report = if opportunity && adaptive_enabled {
            let noise = SpectralDensity::correlated(intensity)
                .map_err(|e| (end, format!("adaptive NHC noise: {e:?}")))?;
            filter.step_with_rear_axle_noise(interval, observations, noise)
        } else {
            filter.step(interval, observations)
        }
        .map_err(|e| (end, format!("filter step: {e:?}")))?;
        *timing_rejections += usize::from(report.timing_rejected);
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
            let motion = colored_nodes.map_or_else(|| trajectory(scenario, end), |nodes| nodes[2]);
            let mut truth = truth_from_motion(motion);
            truth[10..13].copy_from_slice(&accel_bias[i].end.map(|x| -x));
            truth[13..16].copy_from_slice(&gyro_bias[i].end.map(|x| -x));
            score(&snapshot, &truth, &mut accumulators[next_checkpoint])
                .map_err(|e| (end, e.to_string()))?;
            car_accumulators[next_checkpoint]
                .observe(&snapshot, &truth)
                .map_err(|e| (end, format!("car attitude: {e}")))?;
            score_augmented(
                &filter,
                &snapshot,
                &truth,
                motion,
                &mut augmented_accumulators[next_checkpoint],
            )
            .map_err(|e| (end, e.to_string()))?;
            next_checkpoint += 1;
        }
    }
    Ok(())
}

fn score_augmented(
    filter: &NavigationFilter,
    snapshot: &NavigationSnapshot,
    truth: &[f64; 23],
    motion: RigidBodySample,
    accumulator: &mut AugmentedNhcAccumulator,
) -> Result<()> {
    let Some(augmented) = filter
        .gauss_markov_nhc_snapshot()
        .map_err(|e| anyhow!("augmented snapshot {e:?}"))?
    else {
        return Ok(());
    };
    ensure!(
        augmented.epoch_s == snapshot.epoch_s,
        "augmented epoch mismatch"
    );
    ensure!(
        (0..21)
            .all(|i| (0..21).all(|j| augmented.covariance[(i, j)] == snapshot.covariance[(i, j)])),
        "navigation marginal differs from augmented covariance"
    );
    let rear_velocity = Matrix::from_rows(motion.car_to_ecef).T()
        * Vector::from_array(motion.reference.velocity_ecef_mps);
    let nav_error = state_error(truth, &snapshot.state.to_array());
    let mut error = [0.; 23];
    error[..21].copy_from_slice(&nav_error);
    for i in 0..2 {
        error[21 + i] = rear_velocity[i + 1] - f64::from(augmented.residual_mps[i]);
    }
    let covariance =
        std::array::from_fn(|i| std::array::from_fn(|j| f64::from(augmented.covariance[(i, j)])));
    accumulator
        .observe(&error, &covariance)
        .map_err(|e| anyhow!("23-state joint covariance: {e}"))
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
fn truth_state(scenario: Scenario, time: f64) -> [f64; 23] {
    truth_from_motion(trajectory(scenario, time))
}
fn truth_from_motion(motion: RigidBodySample) -> [f64; 23] {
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
fn ideal_inputs(scenario: Scenario, hz: u16) -> Result<Vec<ImuInput>> {
    let dt = 1.0 / f64::from(hz);
    (0..usize::from(scenario.duration_s()) * usize::from(hz))
        .map(|i| {
            let start = i as f64 / f64::from(hz);
            imu_mean([0., 0.5, 1.].map(|fraction| trajectory(scenario, start + fraction * dt)))
        })
        .collect()
}
fn imu_mean(nodes: [RigidBodySample; 3]) -> Result<ImuInput> {
    let mount = quat_from_rpy_deg(MOUNT_DEG[0], MOUNT_DEG[1], MOUNT_DEG[2]);
    let mut force = [0.0; 3];
    let mut rate = [0.0; 3];
    // Simpson quadrature over the entire physical aperture.
    for (motion, weight) in nodes.into_iter().zip([1. / 6., 4. / 6., 1. / 6.]) {
        let sample = motion
            .imu([REAR_M, 0., 0.], mount)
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
}
fn gnss_observation(
    scenario: Scenario,
    time: f64,
    settings: &ConsistencyConfig,
    rng: &mut StdRng,
    previous: &mut [f64; 6],
) -> Result<GnssObservation> {
    gnss_observation_from_motion(
        scenario,
        time,
        trajectory(scenario, time),
        settings,
        rng,
        previous,
    )
}
fn gnss_observation_from_motion(
    scenario: Scenario,
    time: f64,
    motion: RigidBodySample,
    settings: &ConsistencyConfig,
    rng: &mut StdRng,
    previous: &mut [f64; 6],
) -> Result<GnssObservation> {
    let point = motion.point([REAR_M + 0.7, 0.2, -HEIGHT_M]);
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
        velocity_projection: VelocityProjection::Ecef,
        covariance: MeasurementCovariance::correlated(covariance)
            .map_err(|e| anyhow!("receiver covariance: {e:?}"))?,
    })
}

/// Elevation, banking and finite-duration suspension motion on a 3D road.
/// The smooth grade sets the rolling tangent; heave and transient chassis
/// tilt are additional physical motion, including genuine NHC residuals.
fn road_profile(
    t: f64,
    bumpy: bool,
    v: [f64; 2],
    a: [f64; 2],
    jerk: [f64; 2],
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let sinusoid = |amp: f64, frequency: f64| {
        let (s, c) = (frequency * t).sin_cos();
        [
            amp * s,
            amp * frequency * c,
            -amp * frequency.powi(2) * s,
            -amp * frequency.powi(3) * c,
        ]
    };
    let slow_grade = sinusoid(1.2, 0.1);
    let short_grade = sinusoid(0.6, 0.19);
    let [down, down_rate, down_accel, down_jerk] =
        core::array::from_fn(|i| slow_grade[i] + short_grade[i]);
    let speed = v[0].hypot(v[1]);
    let speed_rate = (v[0] * a[0] + v[1] * a[1]) / speed;
    let speed_accel = (a[0].powi(2) + a[1].powi(2) + v[0] * jerk[0] + v[1] * jerk[1]
        - speed_rate.powi(2))
        / speed;
    let norm2 = speed.powi(2) + down_rate.powi(2);
    let cross = speed * down_accel - down_rate * speed_rate;
    let mut pitch = [
        -down_rate.atan2(speed),
        -cross / norm2,
        -(speed * down_jerk - down_rate * speed_accel) / norm2
            + cross * 2. * (speed * speed_rate + down_rate * down_accel) / norm2.powi(2),
    ];
    let bank = sinusoid(0.045, 0.17);
    let bank_short = sinusoid(0.017, 0.43);
    let mut roll = core::array::from_fn(|i| bank[i] + bank_short[i]);
    let mut vertical = [down, down_rate, down_accel];
    if bumpy {
        for (center, width, height, sign) in [
            (14., 0.25_f64, -0.05, 1.),
            (43., 0.20, -0.04, -1.),
            (79., 0.28, -0.06, 1.),
            (113., 0.23, 0.05, -1.),
            (141., 0.19, -0.05, 1.),
            (158., 0.25, -0.04, -1.),
        ] {
            let x = (t - center) / width;
            let g = (-0.5 * x * x).exp();
            let even = [g, -x * g / width, (x * x - 1.) * g / width.powi(2)];
            let odd = [
                x * g,
                (1. - x * x) * g / width,
                (x.powi(3) - 3. * x) * g / width.powi(2),
            ];
            for i in 0..3 {
                vertical[i] += height * even[i];
                pitch[i] += 0.025 * sign * odd[i];
                roll[i] += 0.015 * sign * even[i];
            }
        }
    }
    (vertical, roll, pitch)
}

/// Angular rate and acceleration in the moving car frame for ZYX angles.
fn road_angular_motion(
    roll: [f64; 3],
    pitch: [f64; 3],
    yaw_rate: f64,
    yaw_accel: f64,
) -> ([f64; 3], [f64; 3]) {
    let [r, rd, rdd] = roll;
    let [p, pd, pdd] = pitch;
    let (sr, cr) = r.sin_cos();
    let (sp, cp) = p.sin_cos();
    (
        [
            rd - yaw_rate * sp,
            pd * cr + yaw_rate * sr * cp,
            -pd * sr + yaw_rate * cr * cp,
        ],
        [
            rdd - yaw_accel * sp - yaw_rate * cp * pd,
            pdd * cr - pd * sr * rd
                + yaw_accel * sr * cp
                + yaw_rate * (cr * rd * cp - sr * sp * pd),
            -pdd * sr - pd * cr * rd + yaw_accel * cr * cp
                - yaw_rate * (sr * rd * cp + cr * sp * pd),
        ],
    )
}

/// Smooth analytic rear-axle trajectory, with tangent-aligned yaw except in slip cases.
pub fn trajectory(scenario: Scenario, t: f64) -> RigidBodySample {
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
        Scenario::AccelBrake | Scenario::StraightConstraints => {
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
            roll = 0.1 * (0.3 * t).sin();
            pitch = 0.15 * (0.2 * t).sin();
            yaw = 0.1 * t;
            let rd = 0.03 * (0.3 * t).cos();
            let pd = 0.03 * (0.2 * t).cos();
            let rdd = -0.009 * (0.3 * t).sin();
            let pdd = -0.006 * (0.2 * t).sin();
            omega = [
                rd - 0.1 * pitch.sin(),
                pd * roll.cos() + 0.1 * roll.sin() * pitch.cos(),
                -pd * roll.sin() + 0.1 * roll.cos() * pitch.cos(),
            ];
            alpha = [
                rdd - 0.1 * pitch.cos() * pd,
                pdd * roll.cos() - pd * roll.sin() * rd
                    + 0.1 * (roll.cos() * rd * pitch.cos() - roll.sin() * pitch.sin() * pd),
                -pdd * roll.sin() - pd * roll.cos() * rd
                    + 0.1 * (-roll.sin() * rd * pitch.cos() - roll.cos() * pitch.sin() * pd),
            ];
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
            if matches!(
                scenario,
                Scenario::GradedRoad
                    | Scenario::GradedRoadOutage
                    | Scenario::BumpyRoad
                    | Scenario::BumpyRoadOutage
            ) {
                let bumpy = matches!(scenario, Scenario::BumpyRoad | Scenario::BumpyRoadOutage);
                let (vertical, roll_profile, pitch_profile) = road_profile(t, bumpy, vu, au, ju);
                [p[2], v[2], a[2]] = vertical;
                roll = roll_profile[0];
                pitch = pitch_profile[0];
                (omega, alpha) =
                    road_angular_motion(roll_profile, pitch_profile, omega[2], alpha[2]);
            }
            if matches!(scenario, Scenario::Slip | Scenario::SlipQualified) {
                yaw += 7.0_f64.to_radians();
            }
            if matches!(scenario, Scenario::MildSlip) {
                yaw += 1.0_f64.to_radians();
            }
            if matches!(scenario, Scenario::Heave | Scenario::TurnSlipHeave) {
                // A chassis-fixed rear point moves vertically on the suspension.
                // The signal is correlated physical motion, not receiver noise.
                let rate = std::f64::consts::TAU * 0.83;
                p[2] = 0.04 * (rate * t).sin();
                v[2] = 0.04 * rate * (rate * t).cos();
                a[2] = -0.04 * rate * rate * (rate * t).sin();
            }
            if matches!(scenario, Scenario::PitchMismatch) {
                pitch = 2.0_f64.to_radians();
                omega = [-omega[2] * pitch.sin(), 0., omega[2] * pitch.cos()];
                alpha = [-alpha[2] * pitch.sin(), 0., alpha[2] * pitch.cos()];
            }
        }
    }
    let mut motion = RigidBodySample::from_local_ned(
        ANCHOR,
        p,
        v,
        a,
        quat_from_rpy_deg(roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()),
        omega,
        alpha,
    )
    .unwrap();
    if matches!(scenario, Scenario::TurnSlip | Scenario::TurnSlipHeave) {
        // The physical axle lies ahead of the zero-lateral-velocity point.
        // Keep the true IMU-to-axle geometry fixed while creating yaw-correlated slip.
        motion.reference = motion.point([0.4, 0.0, 0.0]);
    }
    motion
}
fn gaussian(rng: &mut StdRng) -> f64 {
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
    fn gauss_markov_white_spectral_intensity_is_independent_of_nhc_cadence() {
        for stride in [2, 5, 10, 20] {
            let settings = ConsistencyConfig {
                pseudo_stride: stride,
                gauss_markov_nhc: Some(GaussMarkovNhcSettings::default()),
                ..ConsistencyConfig::default()
            };
            let config = filter_config(Scenario::ColoredNhc, &settings).unwrap();
            let intensity = config.noise.rear_axle.intensity();
            assert!((intensity[(0, 0)] - 1e-5).abs() < 1e-10);
            assert!((intensity[(1, 1)] - 1e-5).abs() < 1e-10);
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
            requested_runs: 501,
            completed_runs: 500,
            failures: vec![RunFailure {
                seed: 501,
                epoch_s: 10.0,
                reason: "injected scoring failure".into(),
            }],
            timing_rejections: 0,
            startup_events: vec![],
            checkpoints: vec![checkpoint],
            innovations: std::array::from_fn(|_| InnovationSummary::default()),
            nhc_weights: None,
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
        let truth = truth_state(Scenario::FigureEight, 3.0);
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
            Scenario::PitchRoll,
            Scenario::MildSlip,
            Scenario::TurnSlip,
            Scenario::Heave,
            Scenario::PitchMismatch,
            Scenario::TurnSlipHeave,
            Scenario::Startup,
        ] {
            let t = 8.1;
            let dt = 0.002;
            let before = trajectory(scenario, t - dt).point([REAR_M, 0.0, 0.0]);
            let now = trajectory(scenario, t).point([REAR_M, 0.0, 0.0]);
            let after = trajectory(scenario, t + dt).point([REAR_M, 0.0, 0.0]);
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
    fn yaw_correlated_slip_has_the_intended_rear_velocity() {
        let motion = trajectory(Scenario::TurnSlip, 8.1);
        let c_ce = Matrix::from_rows(motion.car_to_ecef).T();
        let rear_velocity = c_ce * Vector::from_array(motion.reference.velocity_ecef_mps);
        let rolling_velocity =
            c_ce * Vector::from_array(motion.point([-0.4, 0., 0.]).velocity_ecef_mps);
        assert!((rear_velocity[1] - 0.4 * motion.angular_rate_car_radps[2]).abs() < 1e-10);
        assert!(rolling_velocity[1].abs() < 1e-10);
    }

    #[test]
    fn road_grade_and_bump_kinematics_are_consistent_in_three_dimensions() {
        let dt = 0.0005;
        for scenario in [Scenario::GradedRoad, Scenario::BumpyRoadOutage] {
            for t in [8.1, 14.15, 79.25, 141.05] {
                let before = trajectory(scenario, t - dt);
                let now = trajectory(scenario, t);
                let after = trajectory(scenario, t + dt);
                let before_point = before.point([REAR_M, 0., 0.]);
                let point = now.point([REAR_M, 0., 0.]);
                let after_point = after.point([REAR_M, 0., 0.]);
                let rotation = Matrix::from_rows(now.car_to_ecef);
                let rotation_rate = (Matrix::from_rows(after.car_to_ecef)
                    - Matrix::from_rows(before.car_to_ecef))
                    / (2. * dt);
                let body_rate = rotation.T() * rotation_rate;
                let omega = [body_rate[(2, 1)], body_rate[(0, 2)], body_rate[(1, 0)]];
                for (i, angular_rate) in omega.iter().enumerate() {
                    assert!(
                        ((after_point.position_ecef_m[i] - before_point.position_ecef_m[i])
                            / (2. * dt)
                            - point.velocity_ecef_mps[i])
                            .abs()
                            < 1e-4
                    );
                    assert!(
                        ((after_point.velocity_ecef_mps[i] - before_point.velocity_ecef_mps[i])
                            / (2. * dt)
                            - point.acceleration_ecef_mps2[i])
                            .abs()
                            < 1e-4
                    );
                    assert!((angular_rate - now.angular_rate_car_radps[i]).abs() < 1e-5);
                    assert!(
                        ((after.angular_rate_car_radps[i] - before.angular_rate_car_radps[i])
                            / (2. * dt)
                            - now.angular_accel_car_radps2[i])
                            .abs()
                            < 1e-4
                    );
                }
                if matches!(scenario, Scenario::GradedRoad) {
                    let velocity =
                        rotation.T() * Vector::from_array(now.reference.velocity_ecef_mps);
                    assert!(velocity[1].abs() < 1e-10 && velocity[2].abs() < 1e-10);
                }
            }
        }
        // A bump at its crest has real vertical acceleration and chassis tilt.
        let graded = trajectory(Scenario::GradedRoad, 43.);
        let bumped = trajectory(Scenario::BumpyRoadOutage, 43.);
        let acceleration = Vector::from_array(bumped.reference.acceleration_ecef_mps2)
            - Vector::from_array(graded.reference.acceleration_ecef_mps2);
        assert!(acceleration.norm() > 0.8);
    }
}
