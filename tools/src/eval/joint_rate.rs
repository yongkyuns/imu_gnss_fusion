//! Host-only joint Gaussian reference with a persistent noiseless RAW gyro mean.
//! The input `u` is held over one physical aperture; corrected inertial rate is
//! `u + b_omega`. An isotropic random walk relates consecutive apertures. This is
//! a discrete held-aperture model, not a continuous endpoint/Brownian bridge.
//! Gyro data condition all 24 coordinates once, and GNSS also estimates the rate.
//! Original gyro white noise is not added again independently. Core nominal
//! prediction, observation models, injection and reset are reused.
//! This first-order reference excludes product moments, pseudo observations,
//! bias/clock diffusion and accel/gyro white cross noise. It does not establish
//! production qualification or embedded runtime/storage cost.

use anyhow::{Result, bail, ensure};
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::estimation::{
    BlockDiagnostic, InnovationDiagnostic, MeasurementKind, UpdateDiagnostics,
};
use sensor_fusion::navigation::prediction::{ImuInput, Prediction};
use sensor_fusion::navigation::state::{ErrorMatrix, ErrorState, reset_jacobian};
use sensor_fusion::navigation::{
    FilterConfig, GnssObservation, ImuInterval, NavigationSnapshot, NominalState, Observations,
    Phase, StepReport, VelocityProjection,
};
use stack_algebra::robotics::Vector3;

const NAV: usize = 21;
const JOINT: usize = 24;
const ROWS: usize = 6;
const RATE: usize = 21;
const BIAS: usize = 12;
pub const INITIAL_PHYSICAL_RATE_SIGMA_RAD_S: f64 = 1.0;
type Covariance = [[f64; JOINT]; JOINT];
type Cross = [[f64; ROWS]; JOINT];
type Innovation = [[f64; ROWS]; ROWS];
type AccelMap = [[f64; 3]; JOINT];

/// Sensor angular rate relative to inertial space, expressed in sensor axes.
/// It is held over an aperture. The epoch labels its end, not an instantaneous
/// endpoint-rate estimate.
#[derive(Clone, Debug)]
pub struct RateSnapshot {
    pub epoch_s: f64,
    pub mean_rad_s: [f64; 3],
    pub covariance_rad2_s2: [[f64; 3]; 3],
    pub navigation_cross_covariance: [[f64; 3]; NAV],
}

#[derive(Clone, Debug)]
pub struct JointRateFilter {
    config: FilterConfig,
    nominal: NominalState,
    raw_rate: [f64; 3],
    covariance: Covariance,
    epoch_s: f64,
    rate_density: f64,
    last_gnss_stamp_s: Option<f64>,
}

impl JointRateFilter {
    /// Every aperture materializes covariance: gyro itself is an observation.
    /// Failure is transactional. StepReport.correction is the final receiver
    /// injection; the earlier gyro injection is already included in the state.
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
            "joint-rate interval is invalid or noncontiguous"
        );
        ensure!(
            interval.input.is_finite(),
            "joint-rate IMU reading is not finite"
        );
        let dt = interval.end_s - interval.start_s;
        ensure!(
            dt <= f64::from(self.config.max_interval_s),
            "joint-rate interval exceeds configured maximum"
        );
        ensure!(
            !observations.constraints.rear_axle && !observations.constraints.gyro_turn,
            "joint-rate reference does not implement vehicle pseudo observations"
        );
        if let Some(g) = observations.gnss {
            ensure!(
                g.stamp_s.is_finite()
                    && g.position_e.is_finite()
                    && (g.velocity_projection.dimensions() == 0 || g.velocity_e.is_finite()),
                "joint-rate receiver observation is not finite"
            );
            ensure!(
                self.last_gnss_stamp_s.is_none_or(|last| g.stamp_s > last),
                "joint-rate receiver observation was already consumed"
            );
        }
        let considered = considered(&self.config);
        let intensity = self.config.noise.imu.intensity();
        let accel_noise: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| f64::from(intensity[(i, j)]) / dt));
        let gyro_noise: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| f64::from(intensity[(i + 3, j + 3)]) / dt)
        });
        let mut next = self.clone();
        for axis in 0..3 {
            next.covariance[RATE + axis][RATE + axis] += self.rate_density * dt;
        }
        next.condition_gyro(interval.input, &gyro_noise, &considered)?;
        let prediction = Prediction::new(
            &next.nominal,
            ImuInput {
                angular_rate: Vector3::from_array(next.raw_rate.map(|v| v as f32)),
                specific_force: interval.input.specific_force,
            },
            dt as f32,
        )
        .map_err(|e| anyhow::anyhow!("joint-rate core prediction: {e:?}"))?;
        let (transition, accel_map) = prediction_maps(&prediction);
        let prior = next.covariance;
        let propagated_prior = multiply(&transition, &prior);
        let accel_weight = multiply(&accel_map, &accel_noise);
        let mut predicted = multiply(&propagated_prior, &transpose(&transition));
        add(
            &mut predicted,
            &multiply(&accel_weight, &transpose(&accel_map)),
        );
        validate_covariance(&predicted)?;
        let mut diagnostics = UpdateDiagnostics::default();
        let mut endpoint_delta = [0.0; JOINT];
        let mut timing_rejected = false;
        next.covariance = predicted;
        next.nominal = prediction.end;
        if let Some(gnss) = observations.gnss {
            let offset = gnss.stamp_s - f64::from(prediction.start.delay_s) - interval.start_s;
            ensure!(
                (0.0..=dt).contains(&offset),
                "joint-rate receiver epoch is outside its aperture after gyro conditioning"
            );
            let observation = receiver_model(&prediction, offset as f32, gnss, &self.config)?;
            let cross = receiver_cross(&propagated_prior, &accel_weight, &observation);
            let innovation = receiver_innovation(&prior, &accel_noise, &observation);
            let accepted = gate_receiver(&observation, &innovation, &self.config)?;
            diagnostics = accepted.diagnostics;
            if accepted.rows != 0 {
                let (selected_cross, selected_innovation, selected_residual) = select_rows(
                    &cross,
                    &innovation,
                    &observation.residual,
                    &accepted.indices,
                    accepted.rows,
                );
                let (posterior, delta) = condition_joint(
                    &predicted,
                    &selected_cross,
                    &selected_innovation,
                    &selected_residual,
                    accepted.rows,
                    &considered,
                )?;
                if (0.0..=dt).contains(&(offset - delta[18])) {
                    next.covariance = posterior;
                    endpoint_delta = delta;
                } else {
                    // Fixed-prior retry: keep the gyro-conditioned forecast.
                    timing_rejected = true;
                    diagnostics = UpdateDiagnostics::default();
                }
            }
            next.last_gnss_stamp_s = Some(gnss.stamp_s);
        }
        next.inject_and_reset(&endpoint_delta)?;
        next.epoch_s = interval.end_s;
        let correction = ErrorState::from_fn(|i, _| endpoint_delta[i] as f32);
        *self = next;
        Ok(StepReport {
            epoch_s: interval.end_s,
            diagnostics,
            timing_rejected,
            correction,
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
            state: self.nominal,
            covariance,
            phase: Phase::Navigation,
        })
    }

    pub fn rate_snapshot(&self) -> RateSnapshot {
        RateSnapshot {
            epoch_s: self.epoch_s,
            mean_rad_s: std::array::from_fn(|i| {
                self.raw_rate[i] + f64::from(self.nominal.b_omega[i])
            }),
            covariance_rad2_s2: std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    self.covariance[RATE + i][RATE + j]
                        + self.covariance[BIAS + i][BIAS + j]
                        + self.covariance[RATE + i][BIAS + j]
                        + self.covariance[BIAS + i][RATE + j]
                })
            }),
            navigation_cross_covariance: std::array::from_fn(|i| {
                std::array::from_fn(|j| self.covariance[i][RATE + j] + self.covariance[i][BIAS + j])
            }),
        }
    }

    /// Diagnostic-only full-joint score and positive-definiteness check.
    /// Inputs use true-minus-estimate errors. The final three raw-rate errors
    /// are e_physical-e_gyro_correction. Scaling changes coordinates only; the
    /// Cholesky uses no jitter, variance floor, or covariance modification.
    /// A chi-square interpretation additionally requires the stated joint model
    /// and initialization to describe the scored population.
    pub fn physical_rate_joint_nees(
        &self,
        nav_error: &[f64; NAV],
        physical_rate_error: &[f64; 3],
    ) -> Result<f64> {
        let error: [f64; JOINT] = std::array::from_fn(|i| {
            if i < NAV {
                nav_error[i]
            } else {
                physical_rate_error[i - RATE] - nav_error[BIAS + i - RATE]
            }
        });
        ensure!(
            error.iter().all(|v| v.is_finite()),
            "joint-rate scoring error is not finite"
        );
        let mut scale = [0.0; JOINT];
        for (i, value) in scale.iter_mut().enumerate() {
            ensure!(
                self.covariance[i][i].is_finite() && self.covariance[i][i] > 0.0,
                "full joint covariance has a nonpositive diagonal at {i}"
            );
            *value = self.covariance[i][i].sqrt();
        }
        let mut lower = [[0.0; JOINT]; JOINT];
        for i in 0..JOINT {
            for j in 0..=i {
                let mut value = self.covariance[i][j] / scale[i] / scale[j];
                for k in 0..j {
                    value -= lower[i][k] * lower[j][k];
                }
                ensure!(
                    value.is_finite(),
                    "scaled full joint covariance is not finite"
                );
                if i == j {
                    ensure!(
                        value > 0.0,
                        "full joint covariance is not positive definite at {i}"
                    );
                    lower[i][j] = value.sqrt();
                } else {
                    lower[i][j] = value / lower[j][j];
                }
            }
        }
        let mut whitened = [0.0; JOINT];
        for i in 0..JOINT {
            let mut value = error[i] / scale[i];
            for (j, &component) in whitened.iter().enumerate().take(i) {
                value -= lower[i][j] * component;
            }
            whitened[i] = value / lower[i][i];
        }
        let score = whitened.iter().map(|v| v * v).sum::<f64>();
        ensure!(score.is_finite(), "full joint NEES is not finite");
        Ok(score)
    }
}

impl JointRateFilter {
    fn condition_gyro(
        &mut self,
        input: ImuInput,
        noise: &[[f64; 3]; 3],
        considered: &[bool; JOINT],
    ) -> Result<()> {
        let mut cross = [[0.0; ROWS]; JOINT];
        let mut innovation = [[0.0; ROWS]; ROWS];
        let mut residual = [0.0; ROWS];
        for i in 0..3 {
            residual[i] = f64::from(input.angular_rate[i]) - self.raw_rate[i];
            for j in 0..3 {
                innovation[i][j] = self.covariance[RATE + i][RATE + j] + noise[i][j];
            }
            for (state, row) in cross.iter_mut().enumerate() {
                row[i] = self.covariance[state][RATE + i];
            }
        }
        let (covariance, delta) = condition_joint(
            &self.covariance,
            &cross,
            &innovation,
            &residual,
            3,
            considered,
        )?;
        self.covariance = covariance;
        self.inject_and_reset(&delta)
    }

    fn inject_and_reset(&mut self, delta: &[f64; JOINT]) -> Result<()> {
        let navigation = ErrorState::from_fn(|i, _| delta[i] as f32);
        self.nominal = self
            .nominal
            .inject(&navigation)
            .map_err(|e| anyhow::anyhow!("joint-rate core injection: {e:?}"))?;
        for i in 0..3 {
            self.raw_rate[i] += delta[RATE + i];
        }
        let reset = reset_jacobian(&navigation);
        // Apply diag(J21,I3) by its two rotation blocks, including rate crosses.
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
            for row in 0..JOINT {
                let before: [f64; 3] = std::array::from_fn(|i| self.covariance[row][base + i]);
                for i in 0..3 {
                    self.covariance[row][base + i] = (0..3)
                        .map(|j| f64::from(reset[(base + i, base + j)]) * before[j])
                        .sum();
                }
            }
        }
        ensure!(
            self.raw_rate.iter().all(|v| v.is_finite()),
            "joint rate is not finite"
        );
        validate_covariance(&self.covariance)
    }

    /// Physical rate initially has independent N(0,I rad²/s²) uncertainty. Thus
    /// raw mean=-b, P_xu=-P_xb, P_uu=I+P_bb. No truth or first sensor sample
    /// initializes it. Motion intensity is rad²/s³, gyro noise rad²/s.
    pub fn new(
        config: FilterConfig,
        nominal: NominalState,
        prior: Udu<NAV>,
        epoch_s: f64,
        rate_density: f64,
    ) -> Result<Self> {
        config
            .validate()
            .map_err(|e| anyhow::anyhow!("joint-rate configuration: {e:?}"))?;
        nominal
            .validate()
            .map_err(|e| anyhow::anyhow!("joint-rate nominal state: {e:?}"))?;
        ensure!(
            epoch_s.is_finite(),
            "joint-rate initial epoch is not finite"
        );
        ensure!(
            rate_density.is_finite() && rate_density >= 0.0,
            "joint-rate motion intensity must be finite and nonnegative"
        );
        ensure!(
            config
                .noise
                .bias_clock
                .intensity()
                .iter()
                .all(|&v| v == 0.0),
            "joint-rate reference does not implement bias/clock diffusion"
        );
        let imu = config.noise.imu.intensity();
        for i in 0..3 {
            for j in 3..6 {
                ensure!(
                    imu[(i, j)] == 0.0 && imu[(j, i)] == 0.0,
                    "joint-rate reference requires independent accel/gyro white noise"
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
                let value = -f64::from(navigation[(i, BIAS + axis)]);
                covariance[i][RATE + axis] = value;
                covariance[RATE + axis][i] = value;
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
        }
        validate_covariance(&covariance)?;
        Ok(Self {
            config,
            nominal,
            raw_rate: std::array::from_fn(|i| -f64::from(nominal.b_omega[i])),
            covariance,
            epoch_s,
            rate_density,
            last_gnss_stamp_s: None,
        })
    }
}

fn considered(config: &FilterConfig) -> [bool; JOINT] {
    let mut mask = [false; JOINT];
    mask[9..12].fill(!config.calibration.accelerometer_correction);
    mask[12..15].fill(!config.calibration.gyro_correction);
    mask[15..18].fill(!config.calibration.mounting);
    mask[18] = !config.calibration.time_offset;
    mask[19] = !config.calibration.antenna_height;
    mask[20] = !config.calibration.rear_axle_distance;
    mask
}

fn prediction_maps(prediction: &Prediction) -> (Covariance, AccelMap) {
    let phi = prediction.transition();
    let input = prediction.input_jacobian();
    let mut transition = identity::<JOINT>();
    let mut accel = [[0.0; 3]; JOINT];
    for i in 0..NAV {
        for j in 0..NAV {
            transition[i][j] = f64::from(phi[(i, j)]);
        }
        for axis in 0..3 {
            transition[i][RATE + axis] = f64::from(input[(i, 3 + axis)]);
            // Common latent is true mean minus measured mean, i.e. -sensor noise.
            // The receiver uses this same sign, source, and physical aperture.
            accel[i][axis] = f64::from(input[(i, axis)]);
        }
    }
    (transition, accel)
}

struct ReceiverModel {
    rows: usize,
    map: [[f64; JOINT]; ROWS],
    accel: [[f64; 3]; ROWS],
    covariance: Innovation,
    residual: [f64; ROWS],
}

fn receiver_model(
    prediction: &Prediction,
    offset: f32,
    gnss: GnssObservation,
    config: &FilterConfig,
) -> Result<ReceiverModel> {
    let model = prediction
        .gnss_at(offset, &config.geometry)
        .map_err(|e| anyhow::anyhow!("joint-rate core receiver model: {e:?}"))?;
    let dimensions = gnss.velocity_projection.dimensions();
    let projection: [[f64; 3]; 3] = match gnss.velocity_projection {
        VelocityProjection::Ecef => identity(),
        VelocityProjection::HorizontalNed(rotation) => {
            let matrix = rotation.matrix();
            std::array::from_fn(|i| std::array::from_fn(|j| f64::from(matrix[(i, j)])))
        }
        VelocityProjection::Unavailable => [[0.0; 3]; 3],
    };
    let noise = gnss.covariance.covariance();
    let mut result = ReceiverModel {
        rows: 3 + dimensions,
        map: [[0.0; JOINT]; ROWS],
        accel: [[0.0; 3]; ROWS],
        covariance: std::array::from_fn(|i| std::array::from_fn(|j| f64::from(noise[(i, j)]))),
        residual: [0.0; ROWS],
    };
    for row in 0..result.rows {
        for source_row in 0..ROWS {
            let weight = if row < 3 {
                if source_row == row { 1.0 } else { 0.0 }
            } else if source_row >= 3 {
                projection[row - 3][source_row - 3]
            } else {
                0.0
            };
            if weight == 0.0 {
                continue;
            }
            let measured = if source_row < 3 {
                gnss.position_e[source_row]
            } else {
                f64::from(gnss.velocity_e[source_row - 3])
            };
            result.residual[row] += weight * (measured - model.value[source_row]);
            for col in 0..NAV {
                result.map[row][col] += weight * f64::from(model.h[(source_row, col)]);
            }
            for axis in 0..3 {
                result.map[row][RATE + axis] += weight * f64::from(model.d[(source_row, axis + 3)]);
                result.accel[row][axis] += weight * f64::from(model.d[(source_row, axis)]);
            }
        }
    }
    Ok(result)
}

fn receiver_cross(
    mapped_prior: &Covariance,
    accel_weight: &AccelMap,
    model: &ReceiverModel,
) -> Cross {
    let mut cross = multiply(mapped_prior, &transpose(&model.map));
    add(
        &mut cross,
        &multiply(accel_weight, &transpose(&model.accel)),
    );
    cross
}

fn receiver_innovation(
    prior: &Covariance,
    accel_noise: &[[f64; 3]; 3],
    model: &ReceiverModel,
) -> Innovation {
    let mut innovation = multiply(&multiply(&model.map, prior), &transpose(&model.map));
    add(
        &mut innovation,
        &multiply(
            &multiply(&model.accel, accel_noise),
            &transpose(&model.accel),
        ),
    );
    add(&mut innovation, &model.covariance);
    innovation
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
        let marginal = std::array::from_fn(|i| {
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
        let nis: f64 = whitened[..rows].iter().map(|v| v * v).sum();
        ensure!(nis.is_finite(), "joint-rate receiver NIS is not finite");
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

fn select_rows(
    cross: &Cross,
    innovation: &Innovation,
    residual: &[f64; ROWS],
    indices: &[usize; ROWS],
    rows: usize,
) -> (Cross, Innovation, [f64; ROWS]) {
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

/// Joseph covariance with either optimal or zero gains on each coordinate.
fn condition_joint(
    prior: &Covariance,
    cross: &Cross,
    innovation: &Innovation,
    residual: &[f64; ROWS],
    rows: usize,
    considered: &[bool; JOINT],
) -> Result<(Covariance, [f64; JOINT])> {
    let lower = cholesky(innovation, rows)?;
    let whitened = solve_lower(&lower, residual, rows);
    let weighted: Cross = std::array::from_fn(|i| solve_lower(&lower, &cross[i], rows));
    let delta = std::array::from_fn(|i| {
        if considered[i] {
            0.0
        } else {
            weighted[i][..rows]
                .iter()
                .zip(&whitened[..rows])
                .map(|(a, b)| a * b)
                .sum()
        }
    });
    let mut posterior = *prior;
    for i in 0..JOINT {
        for j in 0..=i {
            if !considered[i] || !considered[j] {
                let reduction: f64 = weighted[i][..rows]
                    .iter()
                    .zip(&weighted[j][..rows])
                    .map(|(a, b)| a * b)
                    .sum();
                posterior[i][j] -= reduction;
                posterior[j][i] = posterior[i][j];
            }
        }
    }
    ensure!(
        delta.iter().all(|v: &f64| v.is_finite()),
        "joint-rate correction is not finite"
    );
    validate_covariance(&posterior)?;
    Ok((posterior, delta))
}

fn cholesky(covariance: &Innovation, rows: usize) -> Result<Innovation> {
    ensure!(
        rows > 0 && rows <= ROWS,
        "invalid joint-rate observation dimension"
    );
    let mut lower = [[0.0; ROWS]; ROWS];
    for i in 0..rows {
        for j in 0..=i {
            let mut value = covariance[i][j];
            for k in 0..j {
                value -= lower[i][k] * lower[j][k];
            }
            if i == j {
                ensure!(
                    value.is_finite() && value > 0.0,
                    "joint-rate innovation covariance is not positive definite"
                );
                lower[i][j] = value.sqrt();
            } else {
                lower[i][j] = value / lower[j][j];
            }
        }
    }
    Ok(lower)
}

fn solve_lower(lower: &Innovation, value: &[f64; ROWS], rows: usize) -> [f64; ROWS] {
    let mut result = [0.0; ROWS];
    for i in 0..rows {
        let mut next = value[i];
        for (j, &component) in result.iter().enumerate().take(i) {
            next -= lower[i][j] * component;
        }
        result[i] = next / lower[i][i];
    }
    result
}

fn validate_covariance(covariance: &Covariance) -> Result<()> {
    for (i, row) in covariance.iter().enumerate() {
        if row[i] < 0.0 || row.iter().any(|v| !v.is_finite()) {
            bail!("joint-rate covariance has a negative variance or nonfinite entry at row {i}");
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
            let value = a[i][k];
            if value == 0.0 {
                continue;
            }
            for (destination, &coefficient) in result[i].iter_mut().zip(row) {
                *destination += value * coefficient;
            }
        }
    }
    result
}

fn add<const R: usize, const C: usize>(a: &mut [[f64; C]; R], b: &[[f64; C]; R]) {
    for i in 0..R {
        for j in 0..C {
            a[i][j] += b[i][j];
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
        config.geometry.antenna_fixed_car = Vector3::new(0.7, 0.2, 0.0);
        let mut values = [0.0; 23];
        values[0] = 6_378_137.0;
        values[6] = 1.0;
        values[16] = 1.0;
        values[13] = 0.0002;
        values[14] = -0.0001;
        values[15] = 0.0003;
        values[21] = 1.4;
        values[22] = 1.2;
        let nominal = NominalState::from_array(values).unwrap();
        let covariance = Matrix::from_fn(|i, j| {
            let vi = (i as f32 + 1.0) * 0.002;
            let vj = (j as f32 + 1.0) * 0.002;
            vi * vj + if i == j { 0.01 } else { 0.0 }
        });
        (config, nominal, Udu::from_covariance(&covariance).unwrap())
    }

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual:.17e}, expected={expected:.17e}, tolerance={tolerance:.3e}"
        );
    }

    fn covariance_close(a: &Covariance, b: &Covariance, tolerance: f64) {
        for i in 0..JOINT {
            for j in 0..JOINT {
                close(a[i][j], b[i][j], tolerance);
            }
        }
    }

    #[test]
    fn initialization_is_independent_physical_rate_not_independent_raw_rate() {
        let (config, state, prior) = fixture();
        let filter = JointRateFilter::new(config, state, prior, 0.0, 0.01).unwrap();
        let rate = filter.rate_snapshot();
        for i in 0..3 {
            close(rate.mean_rad_s[i], 0.0, 0.0);
            for j in 0..3 {
                close(
                    rate.covariance_rad2_s2[i][j],
                    if i == j { 1.0 } else { 0.0 },
                    5e-16,
                );
            }
        }
        for row in rate.navigation_cross_covariance {
            for value in row {
                close(value, 0.0, 0.0);
            }
        }
        assert!(filter.covariance[BIAS][RATE] < 0.0);
    }

    #[test]
    fn gyro_conditioning_matches_scalar_physical_rate_and_bias_posterior() {
        let (config, state, _) = fixture();
        let mut variance = Vector::<NAV>::zeros();
        variance[BIAS] = 0.02;
        let prior = Udu::from_diagonal(variance).unwrap();
        let mut filter = JointRateFilter::new(config, state, prior, 0.0, 0.0).unwrap();
        let noise = [[0.04, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.06]];
        let input = ImuInput {
            specific_force: Vector3::new(0.0, 0.0, 0.0),
            angular_rate: Vector3::new(0.3, -0.2, 0.1),
        };
        let pb = filter.covariance[BIAS][BIAS];
        let residual = f64::from(input.angular_rate[0]) + f64::from(state.b_omega[0]);
        let innovation = 1.0 + pb + noise[0][0];
        filter
            .condition_gyro(input, &noise, &[false; JOINT])
            .unwrap();
        let rate = filter.rate_snapshot();
        close(rate.mean_rad_s[0], residual / innovation, 3e-9);
        close(rate.covariance_rad2_s2[0][0], 1.0 - 1.0 / innovation, 3e-16);
        close(
            rate.navigation_cross_covariance[BIAS][0],
            pb / innovation,
            3e-16,
        );
    }

    fn linear_example() -> (Covariance, [[f64; JOINT]; ROWS], Innovation, [f64; ROWS]) {
        let prior = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let v = |k: usize| (k as f64 + 1.0) * 0.01;
                let w = |k: usize| (k % 4) as f64 * 0.03 - 0.045;
                v(i) * v(j) + w(i) * w(j) + if i == j { 0.2 + 0.01 * i as f64 } else { 0.0 }
            })
        });
        let mut h = [[0.0; JOINT]; ROWS];
        for (i, row) in h.iter_mut().enumerate().take(3) {
            row[RATE + i] = 1.0;
        }
        h[3][0] = 0.7;
        h[3][22] = 0.5;
        h[3][6] = 0.1;
        h[4][4] = 1.0;
        h[4][21] = -0.3;
        h[4][19] = 0.3;
        h[5][23] = 0.4;
        h[5][16] = 0.8;
        let mut noise = [[0.0; ROWS]; ROWS];
        for (i, v) in [0.04, 0.05, 0.06, 0.2, 0.3, 0.25].into_iter().enumerate() {
            noise[i][i] = v;
        }
        for (i, j, v) in [(3, 4, 0.03), (3, 5, 0.01), (4, 5, -0.02)] {
            noise[i][j] = v;
            noise[j][i] = v;
        }
        (prior, h, noise, [0.1, -0.2, 0.05, 0.3, -0.15, 0.2])
    }

    #[test]
    fn joint_linear_gyro_then_receiver_equals_one_batch_and_updates_rate() {
        let (prior, h, noise, residual) = linear_example();
        let cross = multiply(&prior, &transpose(&h));
        let mut innovation = multiply(&h, &cross);
        add(&mut innovation, &noise);
        let (batch, delta_batch) = condition_joint(
            &prior,
            &cross,
            &innovation,
            &residual,
            ROWS,
            &[false; JOINT],
        )
        .unwrap();
        let (gc, gs, gr) = select_rows(&cross, &innovation, &residual, &[0, 1, 2, 0, 0, 0], 3);
        let (after_gyro, delta_gyro) =
            condition_joint(&prior, &gc, &gs, &gr, 3, &[false; JOINT]).unwrap();
        let remaining_h = std::array::from_fn(|i| if i < 3 { h[i + 3] } else { [0.0; JOINT] });
        let remaining_cross = multiply(&after_gyro, &transpose(&remaining_h));
        let mut remaining_s = multiply(&remaining_h, &remaining_cross);
        let mut remaining_r = [0.0; ROWS];
        for i in 0..3 {
            remaining_r[i] =
                residual[i + 3] - (0..JOINT).map(|j| h[i + 3][j] * delta_gyro[j]).sum::<f64>();
            for j in 0..3 {
                remaining_s[i][j] += noise[i + 3][j + 3];
            }
        }
        let (sequential, delta_receiver) = condition_joint(
            &after_gyro,
            &remaining_cross,
            &remaining_s,
            &remaining_r,
            3,
            &[false; JOINT],
        )
        .unwrap();
        covariance_close(&batch, &sequential, 3e-15);
        for i in 0..JOINT {
            close(delta_gyro[i] + delta_receiver[i], delta_batch[i], 1e-15);
        }
        assert!(delta_receiver[RATE..].iter().any(|v| v.abs() > 1e-4));
    }

    #[test]
    fn considered_covariance_matches_explicit_arbitrary_gain_joseph() {
        let (prior, h, noise, residual) = linear_example();
        let cross = multiply(&prior, &transpose(&h));
        let mut s = multiply(&h, &cross);
        add(&mut s, &noise);
        let mut mask = [false; JOINT];
        mask[9] = true;
        mask[15] = true;
        mask[19] = true;
        let (actual, delta) = condition_joint(&prior, &cross, &s, &residual, 2, &mask).unwrap();
        let determinant = s[0][0] * s[1][1] - s[0][1] * s[1][0];
        let inverse = [
            [s[1][1] / determinant, -s[0][1] / determinant],
            [-s[1][0] / determinant, s[0][0] / determinant],
        ];
        let gain: [[f64; 2]; JOINT] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if mask[i] {
                    0.0
                } else {
                    cross[i][0] * inverse[0][j] + cross[i][1] * inverse[1][j]
                }
            })
        });
        let expected = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let mut value = prior[i][j];
                for (a, row) in s.iter().enumerate().take(2) {
                    value -= gain[i][a] * cross[j][a] + cross[i][a] * gain[j][a];
                    for (b, &coefficient) in row.iter().enumerate().take(2) {
                        value += gain[i][a] * coefficient * gain[j][b];
                    }
                }
                value
            })
        });
        covariance_close(&actual, &expected, 3e-16);
        for i in 0..JOINT {
            close(
                delta[i],
                gain[i][0] * residual[0] + gain[i][1] * residual[1],
                5e-17,
            );
        }
        close(actual[19][19], prior[19][19], 0.0);
        assert!((actual[19][RATE] - prior[19][RATE]).abs() > 1e-4);
    }

    #[test]
    fn navigation_reset_transports_every_rate_cross_covariance() {
        let (config, state, prior) = fixture();
        let mut filter = JointRateFilter::new(config, state, prior, 0.0, 0.01).unwrap();
        let before = filter.covariance;
        let error: [f64; NAV] = std::array::from_fn(|i| 0.001 * (i as f64 - 10.0));
        let physical_rate_error = [0.02, -0.03, 0.01];
        let score_before = filter
            .physical_rate_joint_nees(&error, &physical_rate_error)
            .unwrap();
        let mut delta = [0.0; JOINT];
        delta[6..9].copy_from_slice(&[0.12, -0.08, 0.05]);
        delta[15..18].copy_from_slice(&[-0.1, 0.06, 0.09]);
        delta[RATE] = 0.03;
        let reset = reset_jacobian(&ErrorState::from_fn(|i, _| delta[i] as f32));
        let transported_error =
            std::array::from_fn(|i| (0..NAV).map(|j| f64::from(reset[(i, j)]) * error[j]).sum());
        filter.inject_and_reset(&delta).unwrap();
        close(
            filter
                .physical_rate_joint_nees(&transported_error, &physical_rate_error)
                .unwrap(),
            score_before,
            1e-13,
        );
        for i in 0..NAV {
            for j in 0..3 {
                let expected = (0..NAV)
                    .map(|k| f64::from(reset[(i, k)]) * before[k][RATE + j])
                    .sum();
                close(filter.covariance[i][RATE + j], expected, 2e-17);
                close(filter.covariance[RATE + j][i], expected, 2e-17);
            }
        }
        for (i, row) in before.iter().enumerate().skip(RATE) {
            for (j, &value) in row.iter().enumerate().skip(RATE) {
                close(filter.covariance[i][j], value, 0.0);
            }
        }
        assert!((filter.covariance[15][RATE] - before[15][RATE]).abs() > 1e-7);
    }

    #[test]
    fn joint_nees_uses_physical_rate_errors_and_checks_full_positive_definiteness() {
        let (config, state, _) = fixture();
        let variance = Vector::from_fn(|i, _| (i as f32 + 1.0) * 0.003);
        let prior = Udu::from_diagonal(variance).unwrap();
        let mut filter = JointRateFilter::new(config, state, prior, 0.0, 0.01).unwrap();
        let navigation = std::array::from_fn(|i| (i as f64 - 10.0) * 0.01);
        let physical = [0.1, -0.2, 0.05];
        let expected = (0..NAV)
            .map(|i| navigation[i] * navigation[i] / f64::from(variance[i]))
            .sum::<f64>()
            + physical.iter().map(|v| v * v).sum::<f64>();
        close(
            filter
                .physical_rate_joint_nees(&navigation, &physical)
                .unwrap(),
            expected,
            1e-12,
        );
        // Diagonals stay positive, but an impossible cross covariance must fail.
        let impossible = 2.0 * (filter.covariance[0][0] * filter.covariance[RATE][RATE]).sqrt();
        filter.covariance[0][RATE] = impossible;
        filter.covariance[RATE][0] = impossible;
        assert!(validate_covariance(&filter.covariance).is_ok());
        assert!(
            filter
                .physical_rate_joint_nees(&[0.0; NAV], &[0.0; 3])
                .is_err()
        );
    }

    fn receiver_at(prediction: &Prediction, offset: f32, config: &FilterConfig) -> GnssObservation {
        let value = prediction.gnss_at(offset, &config.geometry).unwrap().value;
        GnssObservation {
            stamp_s: f64::from(offset) + f64::from(prediction.start.delay_s),
            position_e: Position::new(value[0], value[1], value[2]),
            velocity_e: Vector3::new(value[3] as f32, value[4] as f32, value[5] as f32),
            velocity_projection: VelocityProjection::Ecef,
            covariance: MeasurementCovariance::diagonal(Vector::from_array([
                0.25, 0.25, 0.25, 0.0025, 0.0025, 0.0025,
            ]))
            .unwrap(),
        }
    }

    #[test]
    fn common_accel_source_matches_explicit_noise_quadrature_at_interior_fix() {
        let (config, state, _) = fixture();
        let prediction = Prediction::new(
            &state,
            ImuInput {
                specific_force: Vector3::new(1.2, -0.3, 9.4),
                angular_rate: Vector3::new(0.03, -0.02, 0.1),
            },
            0.02,
        )
        .unwrap();
        let (_, accel) = prediction_maps(&prediction);
        let model = receiver_model(
            &prediction,
            0.009,
            receiver_at(&prediction, 0.009, &config),
            &config,
        )
        .unwrap();
        let root = [[0.1, 0.0, 0.0], [0.02, 0.2, 0.0], [-0.01, 0.03, 0.15]];
        let noise = multiply(&root, &transpose(&root));
        let actual = receiver_cross(&[[0.0; JOINT]; JOINT], &multiply(&accel, &noise), &model);
        let mut expected = [[0.0; ROWS]; JOINT];
        for axis in 0..3 {
            for sign in [-1.0, 1.0] {
                let measured_noise: [f64; 3] =
                    std::array::from_fn(|i| sign * 3.0_f64.sqrt() * root[i][axis]);
                let endpoint: [f64; JOINT] = std::array::from_fn(|i| {
                    -(0..3).map(|k| accel[i][k] * measured_noise[k]).sum::<f64>()
                });
                let receiver: [f64; ROWS] = std::array::from_fn(|i| {
                    -(0..3)
                        .map(|k| model.accel[i][k] * measured_noise[k])
                        .sum::<f64>()
                });
                for i in 0..JOINT {
                    for (j, &value) in receiver.iter().enumerate() {
                        expected[i][j] += endpoint[i] * value / 6.0;
                    }
                }
            }
        }
        for i in 0..JOINT {
            for j in 0..ROWS {
                close(actual[i][j], expected[i][j], 2e-20);
            }
        }
        assert!(actual[3][3].abs() > 1e-7);
    }

    #[test]
    fn opposite_raw_rate_and_bias_directions_preserve_physical_models() {
        let (config, state, _) = fixture();
        let prediction = Prediction::new(
            &state,
            ImuInput {
                specific_force: Vector3::new(1.2, -0.3, 9.4),
                angular_rate: Vector3::new(0.03, -0.02, 0.1),
            },
            0.02,
        )
        .unwrap();
        let (transition, _) = prediction_maps(&prediction);
        for row in transition.iter().take(9) {
            for axis in 0..3 {
                close(row[BIAS + axis] - row[RATE + axis], 0.0, 0.0);
            }
        }
        let model = receiver_model(
            &prediction,
            0.009,
            receiver_at(&prediction, 0.009, &config),
            &config,
        )
        .unwrap();
        for i in 0..ROWS {
            for axis in 0..3 {
                close(
                    model.map[i][BIAS + axis] - model.map[i][RATE + axis],
                    0.0,
                    2e-7,
                );
            }
        }
    }

    #[test]
    fn gyro_white_variance_enters_prediction_once_through_joint_rate() {
        let (mut config, state, _) = fixture();
        config.noise.imu =
            SpectralDensity::diagonal(Vector::from_array([0.0, 0.0, 0.0, 4e-7, 4e-7, 4e-7]))
                .unwrap();
        let prior = Udu::from_diagonal(Vector::zeros()).unwrap();
        let mut filter = JointRateFilter::new(config, state, prior, 0.0, 0.0).unwrap();
        let input = ImuInput {
            specific_force: Vector3::new(0.0, 0.0, 9.8),
            angular_rate: Vector3::from_array(std::array::from_fn(|i| -state.b_omega[i])),
        };
        let prediction = Prediction::new(&state, input, 0.01).unwrap();
        let input_jacobian = prediction.input_jacobian();
        let sample_variance = f64::from(config.noise.imu.intensity()[(3, 3)]) / 0.01;
        let posterior_rate_variance = sample_variance / (1.0 + sample_variance);
        let expected = (0..3)
            .map(|i| f64::from(input_jacobian[(8, 3 + i)]).powi(2) * posterior_rate_variance)
            .sum();
        filter
            .step(
                ImuInterval {
                    start_s: 0.0,
                    end_s: 0.01,
                    input,
                },
                Observations {
                    gnss: None,
                    constraints: ConstraintValidity::default(),
                },
            )
            .unwrap();
        close(filter.covariance[8][8], expected, 1e-19);
        close(
            filter.rate_snapshot().covariance_rad2_s2[2][2],
            posterior_rate_variance,
            5e-16,
        );
    }

    #[test]
    fn unsupported_models_fail_explicitly_and_step_failure_is_transactional() {
        let (mut config, state, prior) = fixture();
        let mut filter = JointRateFilter::new(config, state, prior, 0.0, 0.01).unwrap();
        let covariance = filter.covariance;
        let rate = filter.raw_rate;
        let result = filter.step(
            ImuInterval {
                start_s: 0.0,
                end_s: 0.01,
                input: ImuInput {
                    specific_force: Vector3::new(0.0, 0.0, 0.0),
                    angular_rate: Vector3::new(0.0, 0.0, 0.0),
                },
            },
            Observations {
                gnss: None,
                constraints: ConstraintValidity {
                    rear_axle: true,
                    gyro_turn: false,
                },
            },
        );
        assert!(result.is_err());
        assert_eq!(filter.nominal, state);
        assert_eq!(filter.epoch_s, 0.0);
        assert_eq!(filter.raw_rate, rate);
        covariance_close(&filter.covariance, &covariance, 0.0);
        config.noise.bias_clock =
            SpectralDensity::diagonal(Vector::from_array([0.0, 0.0, 0.0, 1e-9, 0.0, 0.0, 0.0]))
                .unwrap();
        assert!(JointRateFilter::new(config, state, prior, 0.0, 0.01).is_err());
        config.noise.bias_clock = SpectralDensity::diagonal(Vector::zeros()).unwrap();
        let mut intensity = Matrix::<6, 6>::eye();
        intensity[(0, 3)] = 0.1;
        intensity[(3, 0)] = 0.1;
        config.noise.imu = SpectralDensity::correlated(intensity).unwrap();
        assert!(JointRateFilter::new(config, state, prior, 0.0, 0.01).is_err());
    }
}
