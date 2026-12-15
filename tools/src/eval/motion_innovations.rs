//! Per-seed temporal summaries of pre-update gyro innovations.
//!
//! Whiten by the reported Cholesky factor: z=L^-1 residual. Lag pairs use
//! their own left/right means, not the complete-trace mean. Only ten recent
//! vectors are retained. Correlated time samples are not independent trials.

use super::rate_acceleration::GyroDiagnostic;
use anyhow::{Result, ensure};
use serde::Serialize;

const LAGS: [usize; 4] = [1, 2, 5, 10];
const RING: usize = 10;
pub const GYRO_TEMPORAL_SCOPE: &str = "Descriptive within-seed temporal moments. Time samples and lag pairs are correlated; no time-based confidence intervals or independent-time qualification.";

#[derive(Clone, Debug, Serialize)]
pub struct GyroLagSummary {
    pub lag: usize,
    pub pair_count: usize,
    pub previous_sum: [f64; 3],
    pub current_sum: [f64; 3],
    pub previous_sum_squares: [f64; 3],
    pub current_sum_squares: [f64; 3],
    pub sum_products: [f64; 3],
    pub previous_mean: Option<[f64; 3]>,
    pub current_mean: Option<[f64; 3]>,
    /// Centered moments divided by pair_count, not pair_count-1.
    pub previous_variance: Option<[f64; 3]>,
    pub current_variance: Option<[f64; 3]>,
    pub centered_covariance: Option<[f64; 3]>,
    /// None for no pairs or exactly zero paired variance; no floor or clipping.
    pub centered_correlation: [Option<f64>; 3],
}

#[derive(Clone, Debug, Serialize)]
pub struct GyroInnovationSummary {
    pub seed: u64,
    pub completed: bool,
    pub attempted_count: usize,
    pub count: usize,
    pub invalid_count: usize,
    pub first_failure: Option<String>,
    pub first_epoch_s: Option<f64>,
    pub last_epoch_s: Option<f64>,
    pub min_interval_s: Option<f64>,
    pub max_interval_s: Option<f64>,
    /// Three-dimensional NIS, not divided by three.
    pub mean_nis: Option<f64>,
    pub whitened_mean: Option<[f64; 3]>,
    /// Centered second moment divided by count, describing this finite trace.
    pub whitened_variance: Option<[f64; 3]>,
    pub whitened_second_moment: Option<[[f64; 3]; 3]>,
    pub lags: Vec<GyroLagSummary>,
    pub temporal_scope: &'static str,
}

#[derive(Clone, Copy, Debug, Default)]
struct TraceMoments {
    count: usize,
    mean: [f64; 3],
    centered_squares: [f64; 3],
    second_sum: [[f64; 3]; 3],
    nis_sum: f64,
}

impl TraceMoments {
    fn push(&mut self, value: [f64; 3], nis: f64) -> Result<()> {
        self.count += 1;
        let n = self.count as f64;
        for i in 0..3 {
            let delta = value[i] - self.mean[i];
            self.mean[i] += delta / n;
            self.centered_squares[i] += delta * (value[i] - self.mean[i]);
            for j in 0..3 {
                self.second_sum[i][j] += value[i] * value[j];
            }
        }
        self.nis_sum += nis;
        ensure!(
            self.mean
                .iter()
                .chain(&self.centered_squares)
                .all(|x| x.is_finite())
                && self.second_sum.iter().flatten().all(|x| x.is_finite())
                && self.centered_squares.iter().all(|x| *x >= 0.0)
                && self.nis_sum.is_finite(),
            "nonfinite or negative gyro trace moment"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PairMoments {
    count: usize,
    previous_sum: [f64; 3],
    current_sum: [f64; 3],
    previous_sum_squares: [f64; 3],
    current_sum_squares: [f64; 3],
    sum_products: [f64; 3],
    previous_mean: [f64; 3],
    current_mean: [f64; 3],
    previous_centered_squares: [f64; 3],
    current_centered_squares: [f64; 3],
    centered_product: [f64; 3],
}

impl PairMoments {
    fn push(&mut self, previous: [f64; 3], current: [f64; 3]) -> Result<()> {
        self.count += 1;
        let n = self.count as f64;
        for axis in 0..3 {
            let dx = previous[axis] - self.previous_mean[axis];
            let dy = current[axis] - self.current_mean[axis];
            self.previous_mean[axis] += dx / n;
            self.current_mean[axis] += dy / n;
            self.previous_centered_squares[axis] +=
                dx * (previous[axis] - self.previous_mean[axis]);
            self.current_centered_squares[axis] += dy * (current[axis] - self.current_mean[axis]);
            self.centered_product[axis] += dx * (current[axis] - self.current_mean[axis]);
            self.previous_sum[axis] += previous[axis];
            self.current_sum[axis] += current[axis];
            self.previous_sum_squares[axis] += previous[axis] * previous[axis];
            self.current_sum_squares[axis] += current[axis] * current[axis];
            self.sum_products[axis] += previous[axis] * current[axis];
        }
        let arrays = [
            self.previous_sum,
            self.current_sum,
            self.previous_sum_squares,
            self.current_sum_squares,
            self.sum_products,
            self.previous_mean,
            self.current_mean,
            self.previous_centered_squares,
            self.current_centered_squares,
            self.centered_product,
        ];
        ensure!(
            arrays.iter().flatten().all(|x| x.is_finite())
                && self
                    .previous_centered_squares
                    .iter()
                    .chain(&self.current_centered_squares)
                    .all(|x| *x >= 0.0),
            "nonfinite or negative gyro lag moment"
        );
        ensure!(
            self.correlations().iter().flatten().all(|x| x.is_finite()),
            "nonfinite centered gyro lag correlation"
        );
        Ok(())
    }

    fn correlations(&self) -> [Option<f64>; 3] {
        std::array::from_fn(|axis| {
            let x = self.previous_centered_squares[axis];
            let y = self.current_centered_squares[axis];
            (self.count > 0 && x > 0.0 && y > 0.0)
                .then(|| self.centered_product[axis] / x.sqrt() / y.sqrt())
        })
    }

    fn summarize(&self, lag: usize) -> GyroLagSummary {
        let present = self.count > 0;
        let n = self.count as f64;
        GyroLagSummary {
            lag,
            pair_count: self.count,
            previous_sum: self.previous_sum,
            current_sum: self.current_sum,
            previous_sum_squares: self.previous_sum_squares,
            current_sum_squares: self.current_sum_squares,
            sum_products: self.sum_products,
            previous_mean: present.then_some(self.previous_mean),
            current_mean: present.then_some(self.current_mean),
            previous_variance: present.then(|| self.previous_centered_squares.map(|x| x / n)),
            current_variance: present.then(|| self.current_centered_squares.map(|x| x / n)),
            centered_covariance: present.then(|| self.centered_product.map(|x| x / n)),
            centered_correlation: self.correlations(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GyroInnovationAccumulator {
    seed: u64,
    attempted_count: usize,
    invalid_count: usize,
    first_failure: Option<String>,
    first_epoch_s: Option<f64>,
    last_epoch_s: Option<f64>,
    min_interval_s: Option<f64>,
    max_interval_s: Option<f64>,
    moments: TraceMoments,
    pairs: [PairMoments; 4],
    ring: [[f64; 3]; RING],
    next_slot: usize,
}

impl GyroInnovationAccumulator {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            attempted_count: 0,
            invalid_count: 0,
            first_failure: None,
            first_epoch_s: None,
            last_epoch_s: None,
            min_interval_s: None,
            max_interval_s: None,
            moments: TraceMoments::default(),
            pairs: [PairMoments::default(); 4],
            ring: [[0.0; 3]; RING],
            next_slot: 0,
        }
    }

    /// Invalid input is explicit and poisons this trace. Later samples cannot
    /// silently bridge the missing epoch; the caller should fail the run.
    pub fn observe(&mut self, diagnostic: &GyroDiagnostic) -> Result<()> {
        self.attempted_count += 1;
        let result = self.observe_valid(diagnostic);
        if let Err(error) = &result {
            self.invalid_count += 1;
            if self.first_failure.is_none() {
                self.first_failure = Some(format!("epoch {:?}: {error}", diagnostic.epoch_s));
            }
        }
        result
    }

    fn observe_valid(&mut self, diagnostic: &GyroDiagnostic) -> Result<()> {
        ensure!(
            self.first_failure.is_none(),
            "gyro innovation trace already contains an invalid observation"
        );
        ensure!(
            diagnostic.epoch_s.is_finite()
                && self.last_epoch_s.is_none_or(|t| diagnostic.epoch_s > t),
            "gyro innovation epochs must be finite and strictly increasing"
        );
        ensure!(
            diagnostic.residual.iter().all(|x| x.is_finite())
                && diagnostic.lower.iter().flatten().all(|x| x.is_finite())
                && diagnostic.nis.is_finite()
                && diagnostic.nis >= 0.0,
            "nonfinite gyro innovation or invalid NIS"
        );
        let mut whitened = [0.0; 3];
        for i in 0..3 {
            ensure!(
                diagnostic.lower[i][i] > 0.0,
                "nonpositive gyro innovation Cholesky diagonal"
            );
            ensure!(
                (i + 1..3).all(|j| diagnostic.lower[i][j] == 0.0),
                "gyro innovation factor is not lower triangular"
            );
            let mut value = diagnostic.residual[i];
            for (j, previous) in whitened[..i].iter().enumerate() {
                value -= diagnostic.lower[i][j] * previous;
            }
            whitened[i] = value / diagnostic.lower[i][i];
        }
        ensure!(
            whitened.iter().all(|x| x.is_finite()),
            "nonfinite whitened gyro innovation"
        );
        let computed_nis: f64 = whitened.iter().map(|x| x * x).sum();
        ensure!(computed_nis.is_finite(), "nonfinite recomputed gyro NIS");
        // Relative floating-point roundoff allowance; no denominator floor.
        ensure!(
            (computed_nis - diagnostic.nis).abs()
                <= 128.0 * f64::EPSILON * computed_nis.max(diagnostic.nis),
            "reported gyro NIS disagrees with its residual/Cholesky factor"
        );
        let mut moments = self.moments;
        let mut pairs = self.pairs;
        moments.push(whitened, diagnostic.nis)?;
        for (index, lag) in LAGS.into_iter().enumerate() {
            if self.moments.count >= lag {
                pairs[index].push(self.ring[(self.next_slot + RING - lag) % RING], whitened)?;
            }
        }
        // Commit only after every diagnostic and moment validation succeeds.
        if let Some(last) = self.last_epoch_s {
            let dt = diagnostic.epoch_s - last;
            self.min_interval_s = Some(self.min_interval_s.map_or(dt, |x| x.min(dt)));
            self.max_interval_s = Some(self.max_interval_s.map_or(dt, |x| x.max(dt)));
        }
        self.first_epoch_s.get_or_insert(diagnostic.epoch_s);
        self.last_epoch_s = Some(diagnostic.epoch_s);
        self.moments = moments;
        self.pairs = pairs;
        self.ring[self.next_slot] = whitened;
        self.next_slot = (self.next_slot + 1) % RING;
        Ok(())
    }

    pub fn summarize(&self, completed: bool) -> GyroInnovationSummary {
        let present = self.moments.count > 0;
        let n = self.moments.count as f64;
        GyroInnovationSummary {
            seed: self.seed,
            completed: completed && self.invalid_count == 0 && present,
            attempted_count: self.attempted_count,
            count: self.moments.count,
            invalid_count: self.invalid_count,
            first_failure: self.first_failure.clone(),
            first_epoch_s: self.first_epoch_s,
            last_epoch_s: self.last_epoch_s,
            min_interval_s: self.min_interval_s,
            max_interval_s: self.max_interval_s,
            mean_nis: present.then(|| self.moments.nis_sum / n),
            whitened_mean: present.then_some(self.moments.mean),
            whitened_variance: present.then(|| self.moments.centered_squares.map(|x| x / n)),
            whitened_second_moment: present
                .then(|| self.moments.second_sum.map(|row| row.map(|x| x / n))),
            lags: LAGS
                .into_iter()
                .zip(self.pairs)
                .map(|(lag, pair)| pair.summarize(lag))
                .collect(),
            temporal_scope: GYRO_TEMPORAL_SCOPE,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagnostic(index: usize, value: [f64; 3]) -> GyroDiagnostic {
        let lower = [[2.0, 0.0, 0.0], [0.3, 1.5, 0.0], [-0.1, 0.4, 0.8]];
        GyroDiagnostic {
            epoch_s: (index + 1) as f64 * 0.01,
            residual: std::array::from_fn(|i| (0..3).map(|j| lower[i][j] * value[j]).sum()),
            lower,
            nis: value.iter().map(|x| x * x).sum(),
        }
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 5e-12, "{a} != {b}");
    }

    #[test]
    fn streaming_moments_and_pair_centering_match_independent_batch_calculation() {
        let values: Vec<[f64; 3]> = (0..27)
            .map(|i| {
                let t = i as f64;
                [
                    (0.7 * t).sin() + 0.2 * t,
                    (0.4 * t).cos() - 0.3 * t,
                    ((i * 7) % 11) as f64 / 3.0 - 1.0,
                ]
            })
            .collect();
        let mut accumulator = GyroInnovationAccumulator::new(71);
        for (index, value) in values.iter().enumerate() {
            accumulator.observe(&diagnostic(index, *value)).unwrap();
        }
        let summary = accumulator.summarize(true);
        assert!(summary.completed);
        assert_eq!(summary.count, values.len());
        let n = values.len() as f64;
        for axis in 0..3 {
            let mean = values.iter().map(|v| v[axis]).sum::<f64>() / n;
            let variance = values.iter().map(|v| (v[axis] - mean).powi(2)).sum::<f64>() / n;
            close(summary.whitened_mean.unwrap()[axis], mean);
            close(summary.whitened_variance.unwrap()[axis], variance);
            for other in 0..3 {
                let second = values.iter().map(|v| v[axis] * v[other]).sum::<f64>() / n;
                close(summary.whitened_second_moment.unwrap()[axis][other], second);
            }
        }
        close(
            summary.mean_nis.unwrap(),
            values.iter().flatten().map(|x| x * x).sum::<f64>() / n,
        );
        for lag in &summary.lags {
            let count = values.len() - lag.lag;
            assert_eq!(lag.pair_count, count);
            for axis in 0..3 {
                let x: Vec<f64> = values[..count].iter().map(|v| v[axis]).collect();
                let y: Vec<f64> = values[lag.lag..].iter().map(|v| v[axis]).collect();
                let sx: f64 = x.iter().sum();
                let sy: f64 = y.iter().sum();
                let mx = sx / count as f64;
                let my = sy / count as f64;
                let xx: f64 = x.iter().map(|v| (v - mx).powi(2)).sum();
                let yy: f64 = y.iter().map(|v| (v - my).powi(2)).sum();
                let xy: f64 = x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum();
                close(lag.previous_sum[axis], sx);
                close(lag.current_sum[axis], sy);
                close(
                    lag.previous_sum_squares[axis],
                    x.iter().map(|v| v * v).sum(),
                );
                close(lag.current_sum_squares[axis], y.iter().map(|v| v * v).sum());
                close(
                    lag.sum_products[axis],
                    x.iter().zip(&y).map(|(a, b)| a * b).sum(),
                );
                close(lag.previous_mean.unwrap()[axis], mx);
                close(lag.current_mean.unwrap()[axis], my);
                close(lag.previous_variance.unwrap()[axis], xx / count as f64);
                close(lag.current_variance.unwrap()[axis], yy / count as f64);
                close(lag.centered_covariance.unwrap()[axis], xy / count as f64);
                close(
                    lag.centered_correlation[axis].unwrap(),
                    xy / xx.sqrt() / yy.sqrt(),
                );
            }
        }
    }

    #[test]
    fn constant_or_empty_pairs_have_no_fabricated_correlation() {
        let mut accumulator = GyroInnovationAccumulator::new(72);
        let empty = accumulator.summarize(true);
        assert!(!empty.completed);
        assert!(empty.mean_nis.is_none());
        for index in 0..15 {
            // Identity makes the zero centered variance exact.
            accumulator
                .observe(&GyroDiagnostic {
                    epoch_s: index as f64,
                    residual: [1.0, 2.0, 3.0],
                    lower: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    nis: 14.0,
                })
                .unwrap();
        }
        let summary = accumulator.summarize(true);
        assert_eq!(summary.whitened_variance, Some([0.0; 3]));
        for lag in summary.lags {
            assert_eq!(lag.pair_count, 15 - lag.lag);
            assert_eq!(lag.centered_correlation, [None; 3]);
        }
    }

    #[test]
    fn invalid_diagnostic_is_explicit_and_poisons_later_observations() {
        let mut accumulator = GyroInnovationAccumulator::new(73);
        accumulator
            .observe(&diagnostic(0, [0.1, 0.2, 0.3]))
            .unwrap();
        let mut invalid = diagnostic(1, [0.2, 0.3, 0.4]);
        invalid.lower[1][1] = 0.0;
        assert!(accumulator.observe(&invalid).is_err());
        assert!(
            accumulator
                .observe(&diagnostic(2, [0.4, 0.1, 0.3]))
                .is_err()
        );
        let summary = accumulator.summarize(true);
        assert!(!summary.completed);
        assert_eq!(summary.count, 1);
        assert_eq!(summary.attempted_count, 3);
        assert_eq!(summary.invalid_count, 2);
        assert!(summary.first_failure.unwrap().contains("nonpositive"));
        for lag in summary.lags {
            assert_eq!(lag.pair_count, 0);
        }
    }

    #[test]
    fn nonfinite_inconsistent_or_repeated_diagnostics_are_rejected() {
        let valid = diagnostic(0, [0.1, 0.2, 0.3]);
        for kind in 0..4 {
            let mut invalid = valid.clone();
            match kind {
                0 => invalid.residual[0] = f64::NAN,
                1 => invalid.lower[0][2] = 0.1,
                2 => invalid.nis = -1.0,
                _ => invalid.nis += 1.0,
            }
            let mut accumulator = GyroInnovationAccumulator::new(74);
            assert!(accumulator.observe(&invalid).is_err());
            assert_eq!(accumulator.summarize(false).invalid_count, 1);
        }
        let mut accumulator = GyroInnovationAccumulator::new(75);
        accumulator.observe(&valid).unwrap();
        assert!(
            accumulator
                .observe(&valid)
                .unwrap_err()
                .to_string()
                .contains("strictly increasing")
        );
    }
}
