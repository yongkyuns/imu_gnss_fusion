//! Ensemble covariance diagnostics at one fixed scenario checkpoint.
//!
//! Call `observe` once per independent run, using errors in the covariance's
//! coordinates and at the same epoch. Consecutive samples from one run are not
//! independent trials. All confidence intervals here are pointwise, not adjusted
//! for a suite's multiple comparisons. Invalid pairs are counted and excluded
//! from the numerical summaries; their presence prevents a coverage pass.

use serde::Serialize;

pub const STATE_DIMENSION: usize = 21;
const SYMMETRY_TOLERANCE: f64 = 1e-6;
const NORMAL_95: f64 = 1.959_963_984_540_054;
const COVERAGE_SIGMAS: [f64; 3] = [1.0, NORMAL_95, 2.575_829_303_548_900_4];
const COVERAGE_PROBABILITIES: [f64; 3] = [0.682_689_492_137_085_9, 0.95, 0.99];
const COVERAGE_95_RANGE: Interval = Interval {
    lower: 0.92,
    upper: 0.98,
};

const GROUPS: [(&str, usize, usize); 9] = [
    ("position_ecef", 0, 3),
    ("velocity_ecef", 3, 3),
    ("sensor_attitude_ecef", 6, 3),
    ("accelerometer_correction_sensor", 9, 3),
    ("gyro_correction_sensor", 12, 3),
    ("sensor_to_car_mount_car", 15, 3),
    ("gnss_time_offset", 18, 1),
    ("antenna_height", 19, 1),
    ("rear_axle_distance", 20, 1),
];

/// An interval on a probability or a dimension-normalized ensemble NEES.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Interval {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverageAssessment {
    Pass,
    Inconclusive,
    Fail,
}

#[derive(Clone, Debug, Serialize)]
pub struct CoverageSummary {
    pub nominal_probability: f64,
    pub standard_deviations: f64,
    pub covered_runs: usize,
    pub observed_probability: Option<f64>,
    pub wilson_95_pointwise: Option<Interval>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CoordinateSummary {
    pub coordinate: usize,
    pub group: &'static str,
    /// Zero-based component within the group; scalar groups have component zero.
    pub component: usize,
    pub mean_error: Option<f64>,
    pub rmse: Option<f64>,
    pub predicted_rms_uncertainty: Option<f64>,
    pub mean_normalized_error: Option<f64>,
    pub mean_squared_normalized_error: Option<f64>,
    pub coverage_68: CoverageSummary,
    pub coverage_95: CoverageSummary,
    pub coverage_99: CoverageSummary,
    /// Only assesses marginal 95% coverage, not all aspects of consistency.
    pub coverage_95_assessment: CoverageAssessment,
}

#[derive(Clone, Debug, Serialize)]
pub struct NeesSummary {
    pub group: &'static str,
    pub first_coordinate: usize,
    pub dimensions: usize,
    pub mean_nees: Option<f64>,
    pub normalized_mean_nees: Option<f64>,
    pub sample_variance_nees: Option<f64>,
    /// A null-reference range, not a confidence interval on actual calibration.
    /// It assumes independent, zero-mean Gaussian errors with correct P.
    pub normalized_mean_95_reference: Option<Interval>,
    pub reference_interval_computation_failed: bool,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct FailureCounts {
    pub non_finite_error: usize,
    pub non_finite_covariance: usize,
    pub non_positive_variance: usize,
    pub asymmetric_covariance: usize,
    pub not_positive_definite: usize,
    pub non_finite_statistic: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ConsistencySummary {
    pub attempted_runs: usize,
    pub valid_runs: usize,
    pub failed_runs: usize,
    pub failed_covariance_runs: usize,
    pub failures: FailureCounts,
    pub statistics_population: &'static str,
    pub interval_scope: &'static str,
    pub coverage_95_engineering_range: Interval,
    /// Tiny antisymmetry in a float covariance is averaged, never regularized.
    pub normalized_symmetry_tolerance: f64,
    pub symmetrized_runs: usize,
    pub max_normalized_asymmetry: f64,
    pub coordinates: [CoordinateSummary; STATE_DIMENSION],
    pub blocks: [NeesSummary; 9],
    pub full_state: NeesSummary,
    pub mean_whitened_error: Option<[f64; STATE_DIMENSION]>,
    /// E[w w^T], not centered covariance: mean error must not be hidden.
    pub whitened_error_second_moment: Option<[[f64; STATE_DIMENSION]; STATE_DIMENSION]>,
}

/// Innovation consistency across independent runs at one physical checkpoint.
/// Rejected observations remain in the statistics; acceptance is only counted.
#[derive(Clone, Debug, Serialize)]
pub struct PointwiseNisSummary {
    pub dimensions: usize,
    pub attempted_runs: usize,
    pub valid_runs: usize,
    pub invalid_runs: usize,
    pub accepted_runs: usize,
    pub mean_nis: Option<f64>,
    pub mean_dimension_normalized_nis: Option<f64>,
    pub sample_variance_nis: Option<f64>,
    pub normalized_mean_95_reference: Option<Interval>,
    pub reference_interval_computation_failed: bool,
    pub statistical_scope: &'static str,
}

/// A NIS value that cannot be included in finite first/second moments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidNis;

impl std::fmt::Display for InvalidNis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("pre-gate NIS must be nonnegative with a finite second moment")
    }
}

impl std::error::Error for InvalidNis {}

/// One measurement family, dimension and fixed epoch; one observation per seed.
/// Use another accumulator if the observation dimension changes. Do not append
/// consecutive times from a run to increase the confidence-test sample count.
#[derive(Clone, Debug)]
pub struct PointwiseNisAccumulator {
    dimensions: usize,
    attempted_runs: usize,
    valid_runs: usize,
    accepted_runs: usize,
    moments: NeesMoments,
}

impl PointwiseNisAccumulator {
    /// `dimensions` must be positive; it is the active observation dimension.
    pub fn new(dimensions: usize) -> Self {
        assert!(dimensions > 0, "NIS observation dimension must be positive");
        Self {
            dimensions,
            attempted_runs: 0,
            valid_runs: 0,
            accepted_runs: 0,
            moments: NeesMoments::default(),
        }
    }

    pub fn observe(&mut self, pre_gate_nis: f64, accepted: bool) -> Result<(), InvalidNis> {
        self.attempted_runs += 1;
        if pre_gate_nis < 0.0 || !(pre_gate_nis * pre_gate_nis).is_finite() {
            return Err(InvalidNis);
        }
        self.valid_runs += 1;
        self.accepted_runs += usize::from(accepted);
        self.moments
            .observe(pre_gate_nis, 1.0 / self.valid_runs as f64);
        Ok(())
    }

    pub fn summarize(&self) -> PointwiseNisSummary {
        // NIS and NEES have the same chi-square reference under their respective
        // matched Gaussian hypotheses, and use the same stable scalar moments.
        let moments = self
            .moments
            .summarize("innovation", 0, self.dimensions, self.valid_runs);
        PointwiseNisSummary {
            dimensions: self.dimensions,
            attempted_runs: self.attempted_runs,
            valid_runs: self.valid_runs,
            invalid_runs: self.attempted_runs - self.valid_runs,
            accepted_runs: self.accepted_runs,
            mean_nis: moments.mean_nees,
            mean_dimension_normalized_nis: moments.normalized_mean_nees,
            sample_variance_nis: moments.sample_variance_nees,
            normalized_mean_95_reference: moments.normalized_mean_95_reference,
            reference_interval_computation_failed: moments.reference_interval_computation_failed,
            statistical_scope: "95% pointwise Gaussian null reference across independent runs at one fixed epoch; all finite pre-gate observations, including rejected ones. Conditional on valid observations if any are missing/invalid; no independent-time or suite-wide claim.",
        }
    }
}

/// A rejected error/covariance pair. No partial statistics are accumulated.
#[derive(Clone, Debug, PartialEq)]
pub enum CovarianceFailure {
    NonFiniteError { coordinate: usize },
    NonFiniteCovariance { row: usize, column: usize },
    NonPositiveVariance { coordinate: usize },
    AsymmetricCovariance { row: usize, column: usize },
    NotPositiveDefinite { coordinate: usize },
    NonFiniteStatistic,
}

impl std::fmt::Display for CovarianceFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteError { coordinate } => {
                write!(f, "non-finite error at coordinate {coordinate}")
            }
            Self::NonFiniteCovariance { row, column } => {
                write!(f, "non-finite covariance at [{row}, {column}]")
            }
            Self::NonPositiveVariance { coordinate } => write!(
                f,
                "non-positive variance at coordinate {coordinate}; full-state scoring requires a positive-definite covariance"
            ),
            Self::AsymmetricCovariance { row, column } => write!(
                f,
                "covariance asymmetry exceeds the normalized tolerance at [{row}, {column}]"
            ),
            Self::NotPositiveDefinite { coordinate } => write!(
                f,
                "covariance is not positive definite at coordinate {coordinate}"
            ),
            Self::NonFiniteStatistic => write!(
                f,
                "normalization or a second moment produced a non-finite statistic"
            ),
        }
    }
}

impl std::error::Error for CovarianceFailure {}

#[derive(Clone, Copy, Debug, Default)]
struct CoordinateMoments {
    mean_error: f64,
    mean_squared_error: f64,
    mean_variance: f64,
    mean_normalized_error: f64,
    mean_squared_normalized_error: f64,
    covered: [usize; 3],
}

impl CoordinateMoments {
    fn observe(&mut self, error: f64, variance: f64, normalized: f64, weight: f64) {
        update_mean(&mut self.mean_error, error, weight);
        update_mean(&mut self.mean_squared_error, error * error, weight);
        update_mean(&mut self.mean_variance, variance, weight);
        update_mean(&mut self.mean_normalized_error, normalized, weight);
        update_mean(
            &mut self.mean_squared_normalized_error,
            normalized * normalized,
            weight,
        );
        for (level, &threshold) in COVERAGE_SIGMAS.iter().enumerate() {
            self.covered[level] += usize::from(normalized.abs() <= threshold);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct NeesMoments {
    mean: f64,
    population_variance: f64,
}

impl NeesMoments {
    fn observe(&mut self, value: f64, weight: f64) {
        let delta = value - self.mean;
        self.mean += weight * delta;
        self.population_variance =
            (1.0 - weight) * self.population_variance + (weight * delta) * (value - self.mean);
    }

    fn summarize(
        &self,
        group: &'static str,
        first_coordinate: usize,
        dimensions: usize,
        runs: usize,
    ) -> NeesSummary {
        let reference = mean_nees_reference(runs, dimensions);
        NeesSummary {
            group,
            first_coordinate,
            dimensions,
            mean_nees: (runs > 0).then_some(self.mean),
            normalized_mean_nees: (runs > 0).then_some(self.mean / dimensions as f64),
            sample_variance_nees: (runs > 1)
                .then(|| self.population_variance * (runs as f64 / (runs - 1) as f64)),
            normalized_mean_95_reference: reference,
            reference_interval_computation_failed: runs > 0 && reference.is_none(),
        }
    }
}

/// Streaming host statistics for independent runs at one fixed checkpoint.
#[derive(Clone, Debug, Default)]
pub struct ConsistencyAccumulator {
    attempted_runs: usize,
    valid_runs: usize,
    failures: FailureCounts,
    coordinates: [CoordinateMoments; STATE_DIMENSION],
    blocks: [NeesMoments; 9],
    full_state: NeesMoments,
    mean_whitened_error: [f64; STATE_DIMENSION],
    whitened_second_moment: [[f64; STATE_DIMENSION]; STATE_DIMENSION],
    symmetrized_runs: usize,
    max_normalized_asymmetry: f64,
}

impl ConsistencyAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(
        &mut self,
        error: &[f64; STATE_DIMENSION],
        covariance: &[[f64; STATE_DIMENSION]; STATE_DIMENSION],
    ) -> Result<(), CovarianceFailure> {
        self.attempted_runs += 1;
        match self.observe_valid_pair(error, covariance) {
            Ok(()) => Ok(()),
            Err(failure) => {
                match failure {
                    CovarianceFailure::NonFiniteError { .. } => self.failures.non_finite_error += 1,
                    CovarianceFailure::NonFiniteCovariance { .. } => {
                        self.failures.non_finite_covariance += 1
                    }
                    CovarianceFailure::NonPositiveVariance { .. } => {
                        self.failures.non_positive_variance += 1
                    }
                    CovarianceFailure::AsymmetricCovariance { .. } => {
                        self.failures.asymmetric_covariance += 1
                    }
                    CovarianceFailure::NotPositiveDefinite { .. } => {
                        self.failures.not_positive_definite += 1
                    }
                    CovarianceFailure::NonFiniteStatistic => {
                        self.failures.non_finite_statistic += 1
                    }
                }
                Err(failure)
            }
        }
    }

    fn observe_valid_pair(
        &mut self,
        error: &[f64; STATE_DIMENSION],
        covariance: &[[f64; STATE_DIMENSION]; STATE_DIMENSION],
    ) -> Result<(), CovarianceFailure> {
        let NormalizedPair {
            normalized,
            correlation,
            max_asymmetry,
        } = normalize_pair(error, covariance)?;
        let whitened = whiten_block(&normalized, &correlation, 0, STATE_DIMENSION)?;
        let full_nees = squared_length(&whitened, STATE_DIMENSION)?;
        let mut block_nees = [0.0; 9];
        for (index, &(_, start, dimensions)) in GROUPS.iter().enumerate() {
            block_nees[index] = squared_length(
                &whiten_block(&normalized, &correlation, start, dimensions)?,
                dimensions,
            )?;
        }

        // All potentially failing arithmetic is checked before updating any moments.
        self.valid_runs += 1;
        let weight = 1.0 / self.valid_runs as f64;
        for j in 0..STATE_DIMENSION {
            self.coordinates[j].observe(error[j], covariance[j][j], normalized[j], weight);
            update_mean(&mut self.mean_whitened_error[j], whitened[j], weight);
            for k in 0..STATE_DIMENSION {
                update_mean(
                    &mut self.whitened_second_moment[j][k],
                    whitened[j] * whitened[k],
                    weight,
                );
            }
        }
        self.full_state.observe(full_nees, weight);
        for (moments, value) in self.blocks.iter_mut().zip(block_nees) {
            moments.observe(value, weight);
        }
        self.symmetrized_runs += usize::from(max_asymmetry > 0.0);
        self.max_normalized_asymmetry = self.max_normalized_asymmetry.max(max_asymmetry);
        Ok(())
    }

    pub fn summarize(&self) -> ConsistencySummary {
        let runs = self.valid_runs;
        let failed_runs = self.attempted_runs - runs;
        ConsistencySummary {
            attempted_runs: self.attempted_runs,
            valid_runs: runs,
            failed_runs,
            failed_covariance_runs: self.failures.non_finite_covariance
                + self.failures.non_positive_variance
                + self.failures.asymmetric_covariance
                + self.failures.not_positive_definite,
            failures: self.failures,
            statistics_population: "Complete finite error/covariance pairs only; conditional on successful scoring if any runs failed.",
            interval_scope: "95% pointwise intervals across independent runs at one fixed checkpoint; no correction for multiple comparisons.",
            coverage_95_engineering_range: COVERAGE_95_RANGE,
            normalized_symmetry_tolerance: SYMMETRY_TOLERANCE,
            symmetrized_runs: self.symmetrized_runs,
            max_normalized_asymmetry: self.max_normalized_asymmetry,
            coordinates: std::array::from_fn(|j| {
                let moments = &self.coordinates[j];
                let &(group, first, _) = GROUPS
                    .iter()
                    .find(|&&(_, first, dimensions)| j >= first && j < first + dimensions)
                    .unwrap();
                let coverage = |level: usize| CoverageSummary {
                    nominal_probability: COVERAGE_PROBABILITIES[level],
                    standard_deviations: COVERAGE_SIGMAS[level],
                    covered_runs: moments.covered[level],
                    observed_probability: (runs > 0)
                        .then(|| moments.covered[level] as f64 / runs as f64),
                    wilson_95_pointwise: wilson_95(moments.covered[level], runs),
                };
                CoordinateSummary {
                    coordinate: j,
                    group,
                    component: j - first,
                    mean_error: (runs > 0).then_some(moments.mean_error),
                    rmse: (runs > 0).then(|| moments.mean_squared_error.sqrt()),
                    predicted_rms_uncertainty: (runs > 0).then(|| moments.mean_variance.sqrt()),
                    mean_normalized_error: (runs > 0).then_some(moments.mean_normalized_error),
                    mean_squared_normalized_error: (runs > 0)
                        .then_some(moments.mean_squared_normalized_error),
                    coverage_68: coverage(0),
                    coverage_95: coverage(1),
                    coverage_99: coverage(2),
                    coverage_95_assessment: assess_coverage(
                        wilson_95(moments.covered[1], runs),
                        failed_runs,
                    ),
                }
            }),
            blocks: std::array::from_fn(|index| {
                let (group, first, dimensions) = GROUPS[index];
                self.blocks[index].summarize(group, first, dimensions, runs)
            }),
            full_state: self
                .full_state
                .summarize("full_state", 0, STATE_DIMENSION, runs),
            mean_whitened_error: (runs > 0).then_some(self.mean_whitened_error),
            whitened_error_second_moment: (runs > 0).then_some(self.whitened_second_moment),
        }
    }
}

/// Diagnostic statistics for the enlarged joint state, in addition to the
/// original 21-state marginal scored by `ConsistencyAccumulator`.
#[derive(Clone, Debug, Serialize)]
pub struct AugmentedNhcSummary {
    pub valid_runs: usize,
    pub joint_nees: NeesSummary,
    pub residual_nees: NeesSummary,
    pub residual_mean_error_mps: [f64; 2],
    pub residual_rmse_mps: [f64; 2],
    pub residual_predicted_rms_sigma_mps: [f64; 2],
    pub residual_coverage_95: [f64; 2],
}

#[derive(Default)]
pub(super) struct AugmentedNhcAccumulator {
    valid_runs: usize,
    joint: NeesMoments,
    residual: NeesMoments,
    axes: [CoordinateMoments; 2],
}

impl AugmentedNhcAccumulator {
    pub fn observe(
        &mut self,
        error: &[f64; 23],
        covariance: &[[f64; 23]; 23],
    ) -> Result<(), CovarianceFailure> {
        let NormalizedPair {
            normalized,
            correlation,
            ..
        } = normalize_pair(error, covariance)?;
        let joint = squared_length(&whiten_block(&normalized, &correlation, 0, 23)?, 23)?;
        let residual = squared_length(&whiten_block(&normalized, &correlation, 21, 2)?, 2)?;
        self.valid_runs += 1;
        let weight = 1. / self.valid_runs as f64;
        self.joint.observe(joint, weight);
        self.residual.observe(residual, weight);
        for axis in 0..2 {
            let i = 21 + axis;
            self.axes[axis].observe(error[i], covariance[i][i], normalized[i], weight);
        }
        Ok(())
    }

    pub fn summarize(&self) -> Option<AugmentedNhcSummary> {
        let n = self.valid_runs;
        (n > 0).then(|| AugmentedNhcSummary {
            valid_runs: n,
            joint_nees: self
                .joint
                .summarize("navigation_and_nhc_residual", 0, 23, n),
            residual_nees: self.residual.summarize("nhc_residual", 21, 2, n),
            residual_mean_error_mps: self.axes.map(|axis| axis.mean_error),
            residual_rmse_mps: self.axes.map(|axis| axis.mean_squared_error.sqrt()),
            residual_predicted_rms_sigma_mps: self.axes.map(|axis| axis.mean_variance.sqrt()),
            residual_coverage_95: self.axes.map(|axis| axis.covered[1] as f64 / n as f64),
        })
    }
}

fn update_mean(mean: &mut f64, value: f64, weight: f64) {
    // A convex combination avoids overflowing a difference between opposite signs.
    *mean = (1.0 - weight) * *mean + weight * value;
}

struct NormalizedPair<const D: usize> {
    normalized: [f64; D],
    correlation: [[f64; D]; D],
    max_asymmetry: f64,
}

fn normalize_pair<const D: usize>(
    error: &[f64; D],
    covariance: &[[f64; D]; D],
) -> Result<NormalizedPair<D>, CovarianceFailure> {
    let mut normalized = [0.0; D];
    let mut sigma = [0.0; D];
    for j in 0..D {
        if !error[j].is_finite() {
            return Err(CovarianceFailure::NonFiniteError { coordinate: j });
        }
        if !covariance[j][j].is_finite() {
            return Err(CovarianceFailure::NonFiniteCovariance { row: j, column: j });
        }
        if covariance[j][j] <= 0.0 {
            return Err(CovarianceFailure::NonPositiveVariance { coordinate: j });
        }
        sigma[j] = covariance[j][j].sqrt();
        normalized[j] = error[j] / sigma[j];
        if !(error[j] * error[j]).is_finite() || !(normalized[j] * normalized[j]).is_finite() {
            return Err(CovarianceFailure::NonFiniteStatistic);
        }
    }
    // Scaling to a correlation matrix avoids mixing metres, radians and seconds
    // in the Cholesky pivot test. Only roundoff-sized asymmetry is averaged.
    let mut correlation = [[0.0; D]; D];
    let mut max_asymmetry: f64 = 0.0;
    for row in 0..D {
        correlation[row][row] = 1.0;
        for column in 0..row {
            for (r, c) in [(row, column), (column, row)] {
                if !covariance[r][c].is_finite() {
                    return Err(CovarianceFailure::NonFiniteCovariance { row: r, column: c });
                }
            }
            let a = (covariance[row][column] / sigma[row]) / sigma[column];
            let b = (covariance[column][row] / sigma[row]) / sigma[column];
            if !a.is_finite() || !b.is_finite() {
                return Err(CovarianceFailure::NonFiniteStatistic);
            }
            let asymmetry = (a - b).abs();
            max_asymmetry = max_asymmetry.max(asymmetry);
            if asymmetry > SYMMETRY_TOLERANCE {
                return Err(CovarianceFailure::AsymmetricCovariance { row, column });
            }
            correlation[row][column] = a * 0.5 + b * 0.5;
            correlation[column][row] = correlation[row][column];
        }
    }
    Ok(NormalizedPair {
        normalized,
        correlation,
        max_asymmetry,
    })
}

fn whiten_block<const D: usize>(
    normalized: &[f64; D],
    correlation: &[[f64; D]; D],
    start: usize,
    dimensions: usize,
) -> Result<[f64; D], CovarianceFailure> {
    let mut lower = [[0.0; D]; D];
    let mut whitened = [0.0; D];
    for row in 0..dimensions {
        for column in 0..=row {
            let mut value = correlation[start + row][start + column];
            for (&a, &b) in lower[row][..column].iter().zip(&lower[column][..column]) {
                value -= a * b;
            }
            if !value.is_finite() {
                return Err(CovarianceFailure::NonFiniteStatistic);
            }
            lower[row][column] = if row == column {
                if value <= 0.0 {
                    return Err(CovarianceFailure::NotPositiveDefinite {
                        coordinate: start + row,
                    });
                }
                value.sqrt()
            } else {
                value / lower[column][column]
            };
        }
        let mut residual = normalized[start + row];
        for (column, &value) in whitened.iter().enumerate().take(row) {
            residual -= lower[row][column] * value;
        }
        whitened[row] = residual / lower[row][row];
        if !(whitened[row] * whitened[row]).is_finite() {
            return Err(CovarianceFailure::NonFiniteStatistic);
        }
    }
    Ok(whitened)
}

fn squared_length<const D: usize>(
    values: &[f64; D],
    dimensions: usize,
) -> Result<f64, CovarianceFailure> {
    let result = values[..dimensions].iter().map(|v| v * v).sum::<f64>();
    // The NEES variance also needs a representable second moment.
    if (result * result).is_finite() {
        Ok(result)
    } else {
        Err(CovarianceFailure::NonFiniteStatistic)
    }
}

fn wilson_95(covered: usize, runs: usize) -> Option<Interval> {
    if runs == 0 {
        return None;
    }
    let n = runs as f64;
    let p = covered as f64 / n;
    let z2 = NORMAL_95 * NORMAL_95;
    let denominator = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denominator;
    let radius = NORMAL_95 * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt() / denominator;
    Some(Interval {
        lower: (center - radius).max(0.0),
        upper: (center + radius).min(1.0),
    })
}

fn assess_coverage(interval: Option<Interval>, failed_runs: usize) -> CoverageAssessment {
    let Some(interval) = interval else {
        return CoverageAssessment::Inconclusive;
    };
    if interval.upper < COVERAGE_95_RANGE.lower || interval.lower > COVERAGE_95_RANGE.upper {
        CoverageAssessment::Fail
    } else if failed_runs == 0
        && interval.lower >= COVERAGE_95_RANGE.lower
        && interval.upper <= COVERAGE_95_RANGE.upper
    {
        CoverageAssessment::Pass
    } else {
        CoverageAssessment::Inconclusive
    }
}

fn mean_nees_reference(runs: usize, dimensions: usize) -> Option<Interval> {
    let degrees = runs.checked_mul(dimensions)?;
    if degrees == 0 {
        return None;
    }
    Some(Interval {
        lower: chi_square_quantile(0.025, degrees)? / degrees as f64,
        upper: chi_square_quantile(0.975, degrees)? / degrees as f64,
    })
}

// Invert the regularized gamma CDF, rather than a normal approximation. Tests
// cover both tails for 1..42,000 degrees of freedom against independent values.
// Iteration exhaustion returns None and is reported explicitly by NeesSummary.
fn chi_square_quantile(probability: f64, degrees: usize) -> Option<f64> {
    let a = degrees as f64 * 0.5;
    let log_gamma_a = log_gamma(a);
    let mut lower = 0.0;
    let mut upper = degrees as f64 + 16.0 * (2.0 * degrees as f64).sqrt() + 64.0;
    if regularized_gamma(a, upper * 0.5, log_gamma_a)? < probability {
        return None;
    }
    for _ in 0..96 {
        let middle = lower + (upper - lower) * 0.5;
        if middle == lower || middle == upper {
            break;
        }
        if regularized_gamma(a, middle * 0.5, log_gamma_a)? < probability {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    Some(lower + (upper - lower) * 0.5)
}

fn log_gamma(value: f64) -> f64 {
    // Lanczos, g = 7; the only arguments needed here are positive half-integers.
    const COEFFICIENTS: [f64; 8] = [
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = value - 1.0;
    let sum = COEFFICIENTS
        .iter()
        .enumerate()
        .fold(0.999_999_999_999_809_9, |sum, (i, c)| {
            sum + c / (z + i as f64 + 1.0)
        });
    let t = z + 7.5;
    0.918_938_533_204_672_7 + (z + 0.5) * t.ln() - t + sum.ln()
}

fn regularized_gamma(a: f64, x: f64, log_gamma_a: f64) -> Option<f64> {
    if x == 0.0 {
        return Some(0.0);
    }
    let scale = (a * x.ln() - x - log_gamma_a).exp();
    let tolerance = 8.0 * f64::EPSILON;
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        for index in 1..=100_000 {
            term *= x / (a + index as f64);
            sum += term;
            if term.abs() <= sum.abs() * tolerance {
                let result = scale * sum;
                return result.is_finite().then(|| result.clamp(0.0, 1.0));
            }
        }
    } else {
        // Continued fraction for the upper tail (modified Lentz recurrence).
        let nonzero = |value: f64| {
            if value.abs() < 1e-300 {
                1e-300_f64.copysign(value)
            } else {
                value
            }
        };
        let mut b = x + 1.0 - a;
        let mut c = 1e300;
        let mut d = 1.0 / b;
        let mut fraction = d;
        for index in 1..=100_000 {
            let i = index as f64;
            let numerator = -i * (i - a);
            b += 2.0;
            d = 1.0 / nonzero(numerator * d + b);
            c = nonzero(b + numerator / c);
            let change = d * c;
            fraction *= change;
            if (change - 1.0).abs() <= tolerance {
                let result = 1.0 - scale * fraction;
                return result.is_finite().then(|| result.clamp(0.0, 1.0));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    fn diagonal_covariance(value: f64) -> [[f64; STATE_DIMENSION]; STATE_DIMENSION] {
        std::array::from_fn(|row| {
            std::array::from_fn(|column| if row == column { value } else { 0.0 })
        })
    }

    fn normal(rng: &mut StdRng) -> f64 {
        let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
        radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
    }

    #[test]
    fn independent_gaussian_errors_and_scaled_covariances() {
        let mut rng = StdRng::seed_from_u64(0x434f_5641_5249_414e);
        let mut correct = ConsistencyAccumulator::new();
        let mut too_small = ConsistencyAccumulator::new();
        let mut too_large = ConsistencyAccumulator::new();
        let covariance = diagonal_covariance(1.0);
        let small = diagonal_covariance(0.25);
        let large = diagonal_covariance(4.0);
        for _ in 0..4_000 {
            let error = std::array::from_fn(|_| normal(&mut rng));
            correct.observe(&error, &covariance).unwrap();
            too_small.observe(&error, &small).unwrap();
            too_large.observe(&error, &large).unwrap();
        }
        let correct = correct.summarize();
        let too_small = too_small.summarize();
        let too_large = too_large.summarize();
        let reference = correct.full_state.normalized_mean_nees.unwrap();
        assert!((reference - 1.0).abs() < 0.03);
        assert!(
            (too_small.full_state.normalized_mean_nees.unwrap() / reference - 4.0).abs() < 1e-12
        );
        assert!(
            (too_large.full_state.normalized_mean_nees.unwrap() / reference - 0.25).abs() < 1e-12
        );
        for j in 0..STATE_DIMENSION {
            assert!(correct.mean_whitened_error.unwrap()[j].abs() < 0.06);
            assert!((correct.whitened_error_second_moment.unwrap()[j][j] - 1.0).abs() < 0.09);
            assert_eq!(
                correct.coordinates[j].coverage_95_assessment,
                CoverageAssessment::Pass
            );
            assert_eq!(
                too_small.coordinates[j].coverage_95_assessment,
                CoverageAssessment::Fail
            );
            assert_eq!(
                too_large.coordinates[j].coverage_95_assessment,
                CoverageAssessment::Fail
            );
        }
    }

    #[test]
    fn missing_cross_covariance_is_visible_even_when_marginal_scores_match() {
        let mut rng = StdRng::seed_from_u64(0x4352_4f53_5343_4f56);
        let diagonal = diagonal_covariance(1.0);
        let mut covariance = diagonal;
        covariance[0][1] = 0.8;
        covariance[1][0] = 0.8;
        let mut correct = ConsistencyAccumulator::new();
        let mut missing = ConsistencyAccumulator::new();
        for _ in 0..4_000 {
            let mut error = std::array::from_fn(|_| normal(&mut rng));
            error[1] = 0.8 * error[0] + 0.6 * error[1];
            correct.observe(&error, &covariance).unwrap();
            missing.observe(&error, &diagonal).unwrap();
        }
        let correct = correct.summarize();
        let missing = missing.summarize();
        assert_eq!(
            correct.coordinates[0].mean_squared_normalized_error,
            missing.coordinates[0].mean_squared_normalized_error
        );
        assert_eq!(
            correct.coordinates[1].coverage_95.observed_probability,
            missing.coordinates[1].coverage_95.observed_probability
        );
        assert!(correct.whitened_error_second_moment.unwrap()[0][1].abs() < 0.06);
        assert!(missing.whitened_error_second_moment.unwrap()[0][1] > 0.70);
    }

    #[test]
    fn mixed_units_do_not_change_nees_and_blocks_use_marginal_covariances() {
        let mut covariance = diagonal_covariance(1.0);
        covariance[0][18] = 0.8;
        covariance[18][0] = 0.8;
        let mut error = [0.0; STATE_DIMENSION];
        error[0] = 1.0;
        let mut original = ConsistencyAccumulator::new();
        original.observe(&error, &covariance).unwrap();
        let scales: [f64; STATE_DIMENSION] = std::array::from_fn(|j| 10.0_f64.powi(j as i32 - 10));
        let scaled_error = std::array::from_fn(|j| error[j] * scales[j]);
        let scaled_covariance = std::array::from_fn(|r| {
            std::array::from_fn(|c| covariance[r][c] * scales[r] * scales[c])
        });
        let mut scaled = ConsistencyAccumulator::new();
        scaled.observe(&scaled_error, &scaled_covariance).unwrap();
        let original = original.summarize();
        let scaled = scaled.summarize();
        assert!((original.full_state.mean_nees.unwrap() - 1.0 / 0.36).abs() < 1e-12);
        assert!(
            (original.full_state.mean_nees.unwrap() - scaled.full_state.mean_nees.unwrap()).abs()
                < 1e-12
        );
        assert_eq!(original.blocks[0].mean_nees, Some(1.0));
        assert_eq!(original.blocks[6].mean_nees, Some(0.0));
    }

    #[test]
    fn invalid_covariances_are_counted_without_partial_statistics_or_jitter() {
        let mut accumulator = ConsistencyAccumulator::new();
        let error = [0.0; STATE_DIMENSION];
        let mut covariance = diagonal_covariance(1.0);
        covariance[0][1] = 2.0;
        covariance[1][0] = 2.0;
        assert!(matches!(
            accumulator.observe(&error, &covariance),
            Err(CovarianceFailure::NotPositiveDefinite { .. })
        ));
        covariance = diagonal_covariance(1.0);
        covariance[0][0] = 0.0;
        assert!(matches!(
            accumulator.observe(&error, &covariance),
            Err(CovarianceFailure::NonPositiveVariance { .. })
        ));
        covariance[0][0] = f64::NAN;
        assert!(matches!(
            accumulator.observe(&error, &covariance),
            Err(CovarianceFailure::NonFiniteCovariance { .. })
        ));
        covariance = diagonal_covariance(1.0);
        covariance[0][1] = 0.1;
        assert!(matches!(
            accumulator.observe(&error, &covariance),
            Err(CovarianceFailure::AsymmetricCovariance { .. })
        ));
        let summary = accumulator.summarize();
        assert_eq!(summary.attempted_runs, 4);
        assert_eq!(summary.valid_runs, 0);
        assert_eq!(summary.failed_covariance_runs, 4);
        assert!(summary.full_state.mean_nees.is_none());
        assert!(summary.mean_whitened_error.is_none());
        assert_eq!(
            summary.coordinates[0].coverage_95_assessment,
            CoverageAssessment::Inconclusive
        );
        serde_json::to_string(&summary).unwrap();
    }

    #[test]
    fn confidence_bounds_match_independent_reference_values() {
        // SciPy 1.17: scipy.stats.chi2.ppf([0.025, 0.975], df).
        let fixtures = [
            (1, 0.000_982_069_117_175_255_5, 5.023_886_187_314_888),
            (3, 0.215_795_282_623_897_85, 9.348_403_604_496_148),
            (21, 10.282_897_782_522_863, 35.478_875_905_727_264),
            (2_100, 1_974.884_604_193_580_3, 2_228.903_748_052_000_5),
            (42_000, 41_433.845_142_492_54, 42_569.943_456_296_83),
        ];
        for (degrees, lower, upper) in fixtures {
            for (probability, expected) in [(0.025, lower), (0.975, upper)] {
                let computed = chi_square_quantile(probability, degrees).unwrap();
                assert!(
                    (computed - expected).abs() < expected * 2e-10 + 1e-12,
                    "df={degrees} p={probability}: {computed} != {expected}"
                );
            }
        }
        let interval = wilson_95(950, 1_000).unwrap();
        assert!((interval.lower - 0.934_686_179_755_749_1).abs() < 1e-12);
        assert!((interval.upper - 0.961_869_737_607_251_4).abs() < 1e-12);
        assert_eq!(assess_coverage(Some(interval), 0), CoverageAssessment::Pass);
        assert_eq!(
            assess_coverage(Some(interval), 1),
            CoverageAssessment::Inconclusive
        );
        assert_eq!(
            assess_coverage(wilson_95(95, 100), 0),
            CoverageAssessment::Inconclusive
        );
        assert_eq!(
            assess_coverage(wilson_95(800, 1_000), 0),
            CoverageAssessment::Fail
        );
    }

    #[test]
    fn pointwise_nis_includes_rejected_observations_and_counts_invalid_values() {
        let mut accumulator = PointwiseNisAccumulator::new(3);
        for value in [1.0, 2.0, 3.0, 100.0] {
            accumulator.observe(value, value < 8.0).unwrap();
        }
        assert_eq!(accumulator.observe(f64::NAN, false), Err(InvalidNis));
        assert_eq!(accumulator.observe(-1.0, false), Err(InvalidNis));
        let summary = accumulator.summarize();
        assert_eq!(summary.attempted_runs, 6);
        assert_eq!(summary.valid_runs, 4);
        assert_eq!(summary.accepted_runs, 3);
        assert_eq!(summary.invalid_runs, 2);
        assert_eq!(summary.mean_nis, Some(26.5));
        assert_eq!(summary.mean_dimension_normalized_nis, Some(26.5 / 3.0));
        assert!((summary.sample_variance_nis.unwrap() - 7_205.0 / 3.0).abs() < 1e-10);
        let expected = mean_nees_reference(4, 3).unwrap();
        let actual = summary.normalized_mean_95_reference.unwrap();
        assert_eq!(actual.lower, expected.lower);
        assert_eq!(actual.upper, expected.upper);
        assert!(!summary.reference_interval_computation_failed);
        serde_json::to_string(&summary).unwrap();
    }
}
