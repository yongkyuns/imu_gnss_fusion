//! Matched motion/prior host campaign. Nonlinear navigation and covariance
//! linearization remain approximations; every requested seed is retained.

use super::consistency::{self, ConsistencyConfig, PRIOR_STD, Scenario};
use super::motion_innovations::{GyroInnovationAccumulator, GyroInnovationSummary};
use super::rate_acceleration::RateAccelerationFilter;
use super::rate_acceleration_truth::{
    MatchedTruthConfig, TRUTH_CONTRACT, TruthRefinement, generate_matched_truth,
    sample_navigation_truth, supporting_specific_force,
};
use anyhow::{Context, Result, ensure};
use rand::{SeedableRng, rngs::StdRng};
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::geodetic::Position;
use sensor_fusion::navigation::prediction::ImuInput;
use sensor_fusion::navigation::{
    FilterConfig, GnssObservation, ImuInterval, MeasurementCovariance, NominalState, Observations,
    VelocityProjection,
};
use serde::Serialize;
use stack_algebra::Vector;
use stack_algebra::robotics::Vector3;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;

const GNSS_STD: [f64; 6] = [0.8, 0.8, 1.2, 0.05, 0.05, 0.08];
const SENSOR_SIGMA_SCALE: f64 = 2.0;

#[derive(Clone, Debug, Serialize)]
pub struct MatchedCampaignConfig {
    pub runs: usize,
    pub first_seed: u64,
    pub duration_s: u16,
    pub imu_hz: u16,
    pub jerk_density_rad2_s5: f64,
    pub integration_substeps: u16,
    pub truth_hz: u32,
    pub gnss_phase_s: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct SeedStreams {
    pub navigation_prior: u64,
    pub physical_motion: u64,
    pub imu_noise: u64,
    pub gnss_noise: u64,
}

#[derive(Debug, Serialize)]
pub struct MatchedCheckpoint {
    pub epoch_s: f64,
    pub navigation_truth: [f64; 23],
    pub navigation_estimate: [f64; 23],
    pub navigation_error: [f64; 21],
    /// Exact f64 host marginal; no f32 snapshot rounding.
    pub navigation_covariance: [[f64; 21]; 21],
    /// [Corrected inertial sensor endpoint rate xyz, component alpha xyz].
    pub motion_truth: [f64; 6],
    pub motion_estimate: [f64; 6],
    pub motion_error: [f64; 6],
    pub motion_covariance: [[f64; 6]; 6],
    pub navigation_motion_cross_covariance: [[f64; 6]; 21],
    pub joint_nees: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct InnovationRecord {
    pub kind: &'static str,
    /// Completed aperture epoch; physical receiver time is separate.
    pub epoch_s: f64,
    pub physical_receiver_epoch_s: Option<f64>,
    pub dimension: u8,
    pub accepted: bool,
    pub residual: [f64; 3],
    pub lower: [[f64; 3]; 3],
    pub whitened: [f64; 3],
    pub nis: f64,
}

#[derive(Debug, Serialize)]
pub struct InnovationMoments {
    pub kind: &'static str,
    pub count: usize,
    pub accepted_count: usize,
    pub mean_whitened: [Option<f64>; 3],
    pub mean_squared_whitened: [Option<f64>; 3],
    pub mean_dimension_normalized_nis: Option<f64>,
    pub lag_one_product: [Option<f64>; 3],
    pub lag_one_pairs: usize,
    pub scope: &'static str,
}

#[derive(Debug, Serialize)]
pub struct ReceiverEvent {
    pub physical_epoch_s: f64,
    pub stamp_s: f64,
    pub aperture_end_s: f64,
    /// None means the step failed before an observation decision.
    pub timing_rejected: Option<bool>,
    pub accepted_rows: Option<u8>,
}

#[derive(Debug, Serialize)]
pub struct TrialFailure {
    pub epoch_s: f64,
    pub stage: &'static str,
    pub reason: String,
}

#[derive(Debug, Serialize)]
pub struct MatchedTrial {
    pub seed: u64,
    pub streams: SeedStreams,
    pub completed: bool,
    pub completed_apertures: usize,
    pub failure: Option<TrialFailure>,
    pub timing_rejections: usize,
    pub truth_refinement: Option<TruthRefinement>,
    pub checkpoints: Vec<MatchedCheckpoint>,
    pub receiver_events: Vec<ReceiverEvent>,
    pub innovations: Vec<InnovationRecord>,
    pub innovation_moments: Vec<InnovationMoments>,
    pub gyro_innovations: GyroInnovationSummary,
}

#[derive(Debug, Serialize)]
pub struct MatchedCampaignReport {
    pub schema_version: u8,
    pub experiment: &'static str,
    pub settings: MatchedCampaignConfig,
    pub requested_runs: usize,
    pub completed_runs: usize,
    pub failed_runs: usize,
    pub timing_rejections: usize,
    pub fixed_nominal_reference: [f64; 23],
    pub navigation_prior_std: [f64; 21],
    pub initial_physical_rate_sigma_rad_s: f64,
    pub initial_acceleration_sigma_rad_s2: f64,
    pub fixed_specific_force_sensor_mps2: [f64; 3],
    pub imu_white_intensity: [f64; 6],
    pub gnss_nominal_std: [f64; 6],
    pub gnss_reported_variance: [f64; 6],
    pub truth_contract: &'static str,
    pub estimator_contract: &'static str,
    pub observation_contract: &'static str,
    pub statistical_scope: &'static str,
    pub expected_checkpoint_epochs_s: Vec<f64>,
    pub trials: Vec<MatchedTrial>,
}

impl MatchedCampaignReport {
    /// Refuse to overwrite an earlier report.
    pub fn write(&self, directory: &Path) -> Result<()> {
        std::fs::create_dir_all(directory)
            .with_context(|| format!("create {}", directory.display()))?;
        let path = directory.join("report.json");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| format!("create new {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, self)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        Ok(())
    }
}

pub fn run(settings: MatchedCampaignConfig) -> Result<MatchedCampaignReport> {
    validate_settings(&settings)?;
    let reference = consistency::truth_state(Scenario::Stationary, 0.0, 1.0);
    let force = supporting_specific_force(reference)?;
    let filter_config = consistency::filter_config(
        Scenario::Stationary,
        &ConsistencyConfig {
            imu_hz: settings.imu_hz,
            physical_imu_noise_scale: SENSOR_SIGMA_SCALE,
            assumed_imu_noise_scale: SENSOR_SIGMA_SCALE,
            ..ConsistencyConfig::default()
        },
    )?;
    let intensity = filter_config.noise.imu.intensity();
    let imu_white_intensity = std::array::from_fn(|i| f64::from(intensity[(i, i)]));
    let gnss_variance = GNSS_STD.map(|s| f64::from((s * s) as f32));
    let mut trials = Vec::with_capacity(settings.runs);
    for index in 0..settings.runs {
        let seed = settings.first_seed + index as u64;
        eprintln!(
            "matched rate/acceleration: seed {seed} ({}/{})",
            index + 1,
            settings.runs
        );
        trials.push(run_trial(
            &settings,
            filter_config,
            reference,
            force,
            imu_white_intensity,
            gnss_variance,
            seed,
        ));
    }
    let completed_runs = trials.iter().filter(|trial| trial.completed).count();
    let timing_rejections = trials.iter().map(|trial| trial.timing_rejections).sum();
    Ok(MatchedCampaignReport {
        schema_version: 1,
        experiment: "joint_rate_acceleration_matched_motion_and_prior",
        requested_runs: settings.runs,
        completed_runs,
        failed_runs: settings.runs - completed_runs,
        timing_rejections,
        fixed_nominal_reference: reference,
        navigation_prior_std: PRIOR_STD,
        initial_physical_rate_sigma_rad_s: 1.0,
        initial_acceleration_sigma_rad_s2: 1.0,
        fixed_specific_force_sensor_mps2: force,
        imu_white_intensity,
        gnss_nominal_std: GNSS_STD,
        gnss_reported_variance: gnss_variance,
        truth_contract: TRUTH_CONTRACT,
        estimator_contract: "Host first-order joint27 nav/raw endpoint rate/alpha; du=alpha dt, d alpha=sqrt(q_j)dW; one physical gyro-average observation; exact correlated linear motion functionals and common accelerometer aperture noise; production nominal substeps and observation geometry; one window injection/reset. Bias/clock diffusion and vehicle pseudo observations are absent.",
        observation_contract: "2 Hz independent Gaussian ECEF position/velocity fixes at physical end-minus-phase; stamp=physical epoch+sampled constant true delay. The core receives the known physical aperture without a streaming startup/arrival-association claim; estimated-delay association is checked and rejected events are retained. Physical IMU noise variance is Q/T, independent per aperture. Actual sensor variances use the supplied f32 covariance values. GNSS blocks are pre-gate marginals conditioned on the same aperture gyro; they are correlated and their NIS values are not added.",
        statistical_scope: "Independent seeds are the statistical replicates. Motion law and initial priors match the declared model; nonlinear navigation, finite truth mesh, first-order linearization, rotation reset and rate/lever products remain approximations. This is not an exact Gaussian nonlinear null. Every requested seed, missing checkpoint, timing rejection and failure is retained. Innovation time samples and lag summaries within a trial are descriptive, not independent seed samples. Full27 NEES uses the complete physical-coordinate covariance, including nav/motion cross terms, without jitter.",
        expected_checkpoint_epochs_s: (0..=settings.duration_s).map(f64::from).collect(),
        settings,
        trials,
    })
}

fn validate_settings(settings: &MatchedCampaignConfig) -> Result<()> {
    ensure!(settings.runs > 0, "matched runs must be positive");
    ensure!(
        settings
            .first_seed
            .checked_add((settings.runs - 1) as u64)
            .is_some(),
        "seed range overflows u64"
    );
    ensure!(settings.duration_s > 0, "matched duration must be positive");
    ensure!(
        settings.imu_hz >= 20 && settings.imu_hz.is_multiple_of(2),
        "matched IMU rate must be even and at least 20 Hz"
    );
    ensure!(
        settings.jerk_density_rad2_s5.is_finite() && settings.jerk_density_rad2_s5 >= 0.0,
        "jerk density must be finite and nonnegative"
    );
    ensure!(
        settings.integration_substeps > 0,
        "integration substeps must be positive"
    );
    ensure!(
        settings.truth_hz > 0 && settings.truth_hz.is_multiple_of(u32::from(settings.imu_hz)),
        "truth mesh must divide the IMU aperture"
    );
    let cells = settings.truth_hz / u32::from(settings.imu_hz);
    ensure!(
        cells >= 2 && cells.is_multiple_of(2),
        "truth requires paired fine/coarse microcells"
    );
    let dt = 1.0 / f64::from(settings.imu_hz);
    ensure!(
        settings.gnss_phase_s.is_finite() && (0.0..=dt).contains(&settings.gnss_phase_s),
        "GNSS phase is outside the physical aperture"
    );
    let receiver_cell = (dt - settings.gnss_phase_s) * f64::from(settings.truth_hz);
    ensure!(
        (receiver_cell - receiver_cell.round()).abs() < 1e-9
            && (receiver_cell.round() as u64).is_multiple_of(2),
        "GNSS physical epoch must lie on both fine and paired coarse truth meshes"
    );
    Ok(())
}

fn stream_seeds(seed: u64) -> SeedStreams {
    // Distinct fixed domains; estimator subdivisions never enter these seeds.
    SeedStreams {
        navigation_prior: seed ^ 0x4e41_565f_5052_494f,
        physical_motion: seed ^ 0x4d4f_5449_4f4e_5f31,
        imu_noise: seed ^ 0x494d_555f_4e4f_4953,
        gnss_noise: seed ^ 0x474e_5353_4e4f_4953,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_trial(
    settings: &MatchedCampaignConfig,
    config: FilterConfig,
    reference: [f64; 23],
    force: [f64; 3],
    imu_intensity: [f64; 6],
    gnss_variance: [f64; 6],
    seed: u64,
) -> MatchedTrial {
    let streams = stream_seeds(seed);
    let mut gyro_accumulator = GyroInnovationAccumulator::new(seed);
    let mut trial = MatchedTrial {
        seed,
        streams,
        completed: false,
        completed_apertures: 0,
        failure: None,
        timing_rejections: 0,
        truth_refinement: None,
        checkpoints: Vec::new(),
        receiver_events: Vec::new(),
        innovations: Vec::new(),
        innovation_moments: Vec::new(),
        gyro_innovations: GyroInnovationAccumulator::new(seed).summarize(false),
    };
    let mut epoch = 0.0;
    let mut stage = "truth";
    let outcome = (|| -> Result<()> {
        let initial_nav = sample_navigation_truth(reference, PRIOR_STD, streams.navigation_prior)?;
        let truth = generate_matched_truth(
            initial_nav,
            streams.physical_motion,
            MatchedTruthConfig {
                imu_hz: settings.imu_hz,
                duration_s: settings.duration_s,
                jerk_density: settings.jerk_density_rad2_s5,
                gnss_phase_s: settings.gnss_phase_s,
                truth_hz: settings.truth_hz,
                specific_force_sensor_mps2: force,
            },
        )?;
        trial.truth_refinement = Some(truth.refinement.clone());
        stage = "initialization";
        let prior = Udu::from_diagonal(Vector::from_array(PRIOR_STD.map(|s| (s * s) as f32)))
            .map_err(|e| anyhow::anyhow!("navigation prior: {e:?}"))?;
        let nominal =
            NominalState::from_array(reference).map_err(|e| anyhow::anyhow!("nominal: {e:?}"))?;
        let mut filter = RateAccelerationFilter::new(
            config,
            nominal,
            prior,
            0.0,
            settings.jerk_density_rad2_s5,
            usize::from(settings.integration_substeps),
        )?;
        stage = "checkpoint";
        trial.checkpoints.push(checkpoint(
            &filter,
            0.0,
            truth.initial_nav,
            truth.initial_rate,
            truth.initial_alpha,
        )?);
        let mut imu_rng = StdRng::seed_from_u64(streams.imu_noise);
        let mut gnss_rng = StdRng::seed_from_u64(streams.gnss_noise);
        for (index, aperture) in truth.apertures.iter().enumerate() {
            epoch = aperture.end_s;
            stage = "sensor_generation";
            let dt = aperture.end_s - aperture.start_s;
            // Six draws per PHYSICAL aperture; none at numerical substeps.
            let noise: [f64; 6] = std::array::from_fn(|i| {
                (imu_intensity[i] / dt).sqrt() * consistency::gaussian(&mut imu_rng)
            });
            let input = ImuInput {
                specific_force: Vector3::from_array(std::array::from_fn(|i| {
                    (aperture.mean_specific_force[i] - aperture.end_nav[10 + i] + noise[i]) as f32
                })),
                angular_rate: Vector3::from_array(std::array::from_fn(|i| {
                    (aperture.mean_rate[i] - aperture.end_nav[13 + i] + noise[3 + i]) as f32
                })),
            };
            let gnss = aperture
                .gnss
                .as_ref()
                .map(|truth| -> Result<GnssObservation> {
                    let receiver_noise: [f64; 6] = std::array::from_fn(|i| {
                        gnss_variance[i].sqrt() * consistency::gaussian(&mut gnss_rng)
                    });
                    Ok(GnssObservation {
                        stamp_s: truth.epoch_s + truth.nav[20],
                        position_e: Position::from_array(std::array::from_fn(|i| {
                            truth.point.position_ecef_m[i] + receiver_noise[i]
                        })),
                        velocity_e: Vector3::from_array(std::array::from_fn(|i| {
                            (truth.point.velocity_ecef_mps[i] + receiver_noise[3 + i]) as f32
                        })),
                        velocity_projection: VelocityProjection::Ecef,
                        covariance: MeasurementCovariance::diagonal(Vector::from_array(
                            gnss_variance.map(|v| v as f32),
                        ))
                        .map_err(|e| anyhow::anyhow!("receiver covariance: {e:?}"))?,
                    })
                })
                .transpose()?;
            if let (Some(truth), Some(observation)) = (&aperture.gnss, gnss) {
                trial.receiver_events.push(ReceiverEvent {
                    physical_epoch_s: truth.epoch_s,
                    stamp_s: observation.stamp_s,
                    aperture_end_s: epoch,
                    timing_rejected: None,
                    accepted_rows: None,
                });
            }
            stage = "filter_step";
            let report = filter.step(
                ImuInterval {
                    start_s: aperture.start_s,
                    end_s: epoch,
                    input,
                },
                Observations {
                    gnss,
                    ..Observations::default()
                },
            )?;
            trial.completed_apertures += 1;
            trial.timing_rejections += usize::from(report.timing_rejected);
            if gnss.is_some() {
                let event = trial
                    .receiver_events
                    .last_mut()
                    .expect("receiver event was recorded");
                event.timing_rejected = Some(report.timing_rejected);
                event.accepted_rows = Some(report.diagnostics.accepted_rows);
            }
            stage = "innovation";
            let gyro = filter
                .gyro_diagnostic()
                .context("missing completed-aperture gyro diagnostic")?;
            gyro_accumulator.observe(gyro)?;
            trial.innovations.push(innovation_record(
                "gyro",
                epoch,
                None,
                3,
                true,
                gyro.residual,
                gyro.lower,
                gyro.nis,
            )?);
            for (block, name) in report
                .diagnostics
                .blocks
                .iter()
                .take(2)
                .zip(["gnss_position", "gnss_velocity"])
            {
                if !block.present {
                    continue;
                }
                let details = block
                    .innovation
                    .context("missing receiver innovation factor")?;
                trial.innovations.push(innovation_record(
                    name,
                    epoch,
                    aperture.gnss.as_ref().map(|truth| truth.epoch_s),
                    block.dimension,
                    block.accepted,
                    details.residual.map(f64::from),
                    details.lower.map(|row| row.map(f64::from)),
                    f64::from(block.normalized_innovation_squared),
                )?);
            }
            if (index + 1).is_multiple_of(usize::from(settings.imu_hz))
                || index + 1 == truth.apertures.len()
            {
                stage = "checkpoint";
                trial.checkpoints.push(checkpoint(
                    &filter,
                    epoch,
                    aperture.end_nav,
                    aperture.end_rate,
                    aperture.end_alpha,
                )?);
            }
        }
        Ok(())
    })();
    match outcome {
        Ok(()) => trial.completed = true,
        Err(error) => {
            trial.failure = Some(TrialFailure {
                epoch_s: epoch,
                stage,
                reason: format!("{error:#}"),
            })
        }
    }
    trial.innovation_moments = innovation_moments(&trial.innovations, settings.imu_hz);
    trial.gyro_innovations = gyro_accumulator.summarize(trial.completed);
    trial
}

fn checkpoint(
    filter: &RateAccelerationFilter,
    epoch: f64,
    navigation_truth: [f64; 23],
    rate_truth: [f64; 3],
    alpha_truth: [f64; 3],
) -> Result<MatchedCheckpoint> {
    let navigation = filter.snapshot()?;
    let motion = filter.motion_snapshot();
    ensure!(
        navigation.epoch_s == epoch && motion.epoch_s == epoch,
        "checkpoint truth/filter epochs differ"
    );
    let estimate = navigation.state.to_array();
    let navigation_error = consistency::state_error(&navigation_truth, &estimate);
    let rate_error = std::array::from_fn(|i| rate_truth[i] - motion.rate_rad_s[i]);
    let alpha_error = std::array::from_fn(|i| alpha_truth[i] - motion.acceleration_rad_s2[i]);
    let joint_nees = filter.motion_joint_nees(&navigation_error, &rate_error, &alpha_error)?;
    Ok(MatchedCheckpoint {
        epoch_s: epoch,
        navigation_truth,
        navigation_estimate: estimate,
        navigation_error,
        navigation_covariance: motion.navigation_covariance,
        motion_truth: std::array::from_fn(|i| {
            if i < 3 {
                rate_truth[i]
            } else {
                alpha_truth[i - 3]
            }
        }),
        motion_estimate: std::array::from_fn(|i| {
            if i < 3 {
                motion.rate_rad_s[i]
            } else {
                motion.acceleration_rad_s2[i - 3]
            }
        }),
        motion_error: std::array::from_fn(|i| {
            if i < 3 {
                rate_error[i]
            } else {
                alpha_error[i - 3]
            }
        }),
        motion_covariance: motion.covariance,
        navigation_motion_cross_covariance: motion.navigation_cross_covariance,
        joint_nees,
    })
}

#[allow(clippy::too_many_arguments)]
fn innovation_record(
    kind: &'static str,
    epoch_s: f64,
    receiver_epoch: Option<f64>,
    dimension: u8,
    accepted: bool,
    residual: [f64; 3],
    lower: [[f64; 3]; 3],
    nis: f64,
) -> Result<InnovationRecord> {
    let rows = usize::from(dimension);
    ensure!(
        (1..=3).contains(&rows) && nis.is_finite() && nis >= 0.0,
        "invalid innovation dimension or NIS"
    );
    ensure!(
        residual.iter().all(|v| v.is_finite()) && lower.iter().flatten().all(|v| v.is_finite()),
        "nonfinite innovation diagnostic"
    );
    let mut whitened = [0.0; 3];
    for i in 0..rows {
        ensure!(lower[i][i] > 0.0, "nonpositive innovation factor diagonal");
        let mut value = residual[i];
        for (j, &previous) in whitened.iter().enumerate().take(i) {
            value -= lower[i][j] * previous;
        }
        whitened[i] = value / lower[i][i];
    }
    ensure!(
        whitened.iter().all(|v| v.is_finite()),
        "nonfinite whitened innovation"
    );
    Ok(InnovationRecord {
        kind,
        epoch_s,
        physical_receiver_epoch_s: receiver_epoch,
        dimension,
        accepted,
        residual,
        lower,
        whitened,
        nis,
    })
}

fn innovation_moments(records: &[InnovationRecord], imu_hz: u16) -> Vec<InnovationMoments> {
    [("gyro", 1.0 / f64::from(imu_hz)), ("gnss_position", 0.5), ("gnss_velocity", 0.5)]
        .into_iter().map(|(kind, cadence)| {
            let mut sum = [0.0; 3];
            let mut square = [0.0; 3];
            let mut lag = [0.0; 3];
            let mut previous: Option<(f64, [f64; 3])> = None;
            let (mut count, mut accepted, mut pairs) = (0, 0, 0);
            let mut normalized_nis = 0.0;
            for record in records.iter().filter(|record| record.kind == kind) {
                count += 1;
                accepted += usize::from(record.accepted);
                normalized_nis += record.nis / f64::from(record.dimension);
                for i in 0..3 {
                    sum[i] += record.whitened[i];
                    square[i] += record.whitened[i] * record.whitened[i];
                }
                if let Some((epoch, before)) = previous {
                    let gap = record.epoch_s - epoch;
                    if gap > 0.0 && gap <= cadence * 1.5 + 1e-9 {
                        pairs += 1;
                        for i in 0..3 { lag[i] += before[i] * record.whitened[i]; }
                    }
                }
                previous = Some((record.epoch_s, record.whitened));
            }
            InnovationMoments {
                kind, count, accepted_count: accepted,
                mean_whitened: sum.map(|v| (count > 0).then_some(v / count.max(1) as f64)),
                mean_squared_whitened: square.map(|v| (count > 0).then_some(v / count.max(1) as f64)),
                mean_dimension_normalized_nis: (count > 0).then_some(normalized_nis / count.max(1) as f64),
                lag_one_product: lag.map(|v| (pairs > 0).then_some(v / pairs.max(1) as f64)),
                lag_one_pairs: pairs,
                scope: "Within one independent seed; raw whitened lag products, not centered autocorrelation or independent time replicates. Missing-receipt gaps and trial boundaries are excluded. Raw sequences are retained.",
            }
        }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matched_truth_and_prior_are_identical_across_estimator_subdivisions() {
        let mut settings = MatchedCampaignConfig {
            runs: 1,
            first_seed: 51001,
            duration_s: 1,
            imu_hz: 20,
            jerk_density_rad2_s5: 0.01,
            integration_substeps: 1,
            truth_hz: 400,
            gnss_phase_s: 0.005,
        };
        let first = run(settings.clone()).unwrap();
        settings.integration_substeps = 3;
        let second = run(settings).unwrap();
        for report in [&first, &second] {
            assert_eq!(report.completed_runs, 1, "{:?}", report.trials[0].failure);
            assert_eq!(report.failed_runs, 0);
            assert_eq!(report.trials[0].checkpoints.len(), 2);
            assert_eq!(report.trials[0].completed_apertures, 20);
            assert_eq!(report.trials[0].innovation_moments[0].count, 20);
            assert!(
                report.trials[0]
                    .truth_refinement
                    .as_ref()
                    .unwrap()
                    .same_physical_endpoint_and_integral_draws
            );
        }
        for (a, b) in first.trials[0]
            .checkpoints
            .iter()
            .zip(&second.trials[0].checkpoints)
        {
            assert_eq!(a.epoch_s, b.epoch_s);
            assert_eq!(a.navigation_truth, b.navigation_truth);
            assert_eq!(a.motion_truth, b.motion_truth);
        }
        assert_eq!(
            first.trials[0].checkpoints[0].navigation_error,
            second.trials[0].checkpoints[0].navigation_error
        );
        assert_eq!(
            first.trials[0].checkpoints[0].motion_error,
            second.trials[0].checkpoints[0].motion_error
        );
        assert_eq!(first.imu_white_intensity, second.imu_white_intensity);
    }

    #[test]
    fn innovation_lag_does_not_pair_across_a_missing_receipt() {
        let records: Vec<_> = [0.0, 0.01, 0.03]
            .into_iter()
            .map(|epoch| {
                innovation_record(
                    "gyro",
                    epoch,
                    None,
                    3,
                    true,
                    [1.0, 2.0, 3.0],
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    14.0,
                )
                .unwrap()
            })
            .collect();
        let summary = innovation_moments(&records, 100);
        assert_eq!(summary[0].count, 3);
        assert_eq!(summary[0].lag_one_pairs, 1);
        assert_eq!(
            summary[0].lag_one_product,
            [Some(1.0), Some(4.0), Some(9.0)]
        );
        assert_eq!(summary[1].count, 0);
        assert_eq!(summary[1].mean_dimension_normalized_nis, None);
    }
}
