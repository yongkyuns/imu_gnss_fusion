use anyhow::{Context, Result, bail};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use stack_algebra::robotics::UnitQuaternion;
use stack_algebra::{Matrix, Vector};
use std::fs;
use std::path::Path;

use crate::datasets::synthetic_replay::{GnssSample, ImuBiasTruth, ImuSample, TruthSample};

const D2R: f64 = std::f64::consts::PI / 180.0;
const RE: f64 = 6378137.0;
const FLATTENING: f64 = 1.0 / 298.257223563;
const ECCENTRICITY: f64 = 0.0818191908426215;
const E_SQR: f64 = ECCENTRICITY * ECCENTRICITY;
const W_IE: f64 = 7292115.0e-11;

#[derive(Clone, Copy, Debug)]
pub struct InitialState {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub height_m: f64,
    pub vel_car_mps: [f64; 3],
    pub yaw_pitch_roll_deg: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct MotionCommand {
    pub command_type: u8,
    pub yaw_pitch_roll_cmd_deg: [f64; 3],
    pub car_cmd: [f64; 3],
    pub duration_s: f64,
    pub gps_visible: bool,
}

#[derive(Clone, Debug)]
pub struct MotionProfile {
    pub initial: InitialState,
    pub commands: Vec<MotionCommand>,
}

#[derive(Clone, Copy, Debug)]
pub struct PathGenConfig {
    pub imu_hz: f64,
    pub gnss_hz: f64,
    pub sim_osr: u32,
    pub max_accel_mps2: f64,
    pub max_angular_accel_radps2: f64,
    pub max_angular_rate_radps: f64,
}

impl Default for PathGenConfig {
    fn default() -> Self {
        Self {
            imu_hz: 100.0,
            gnss_hz: 2.0,
            sim_osr: 1,
            max_accel_mps2: 10.0,
            max_angular_accel_radps2: 0.5,
            max_angular_rate_radps: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GeneratedPath {
    /// Interval means stamped at the start of each complete IMU aperture.
    pub imu: Vec<ImuSample>,
    pub gnss: Vec<GnssSample>,
    /// Exact trajectory states at the start of those apertures.
    pub truth: Vec<TruthSample>,
    /// Exact trajectory states at the end of those apertures, including the
    /// final state that cannot be obtained by shifting the start-state array.
    pub end_truth: Vec<TruthSample>,
}

#[derive(Clone, Debug)]
pub struct GeneratedMeasurementSet {
    pub reference: GeneratedPath,
    pub imu: Vec<ImuSample>,
    pub gnss: Vec<GnssSample>,
    /// Actual physical biases added to the ideal IMU, including their interval
    /// means and endpoint values. White measurement noise is not a bias state.
    pub bias_truth: Vec<ImuBiasTruth>,
}

#[derive(Clone, Copy, Debug)]
pub enum ImuAccuracy {
    Low,
    Mid,
    High,
}

/// The time-varying part of a physical sensor bias. Brownian and Gauss–Markov
/// drift start at zero; independent offsets are drawn per aperture.
/// `AxisNoise::bias` supplies the initial/constant part and can be drawn from a
/// joint initial prior by the experiment owner.
#[derive(Clone, Copy, Debug, Default)]
pub enum BiasProcess {
    #[default]
    Constant,
    /// Brownian bias drift. Increment covariance is density² times duration.
    RandomWalk { density: [f64; 3] },
    /// Ornstein–Uhlenbeck drift about the constant bias, with exact transition
    /// and jointly sampled endpoint/interval mean. Starts at zero drift, rather
    /// than silently drawing a stationary initial state.
    GaussMarkov {
        stationary_std: [f64; 3],
        correlation_time_s: [f64; 3],
    },
    /// A new independent offset held throughout each aperture. This deliberate
    /// discontinuous model is different from a random walk or infinite time
    /// constant; it is mainly useful as a model-mismatch experiment.
    Independent { std: [f64; 3] },
}

#[derive(Clone, Copy, Debug)]
pub struct AxisNoise {
    /// Physical bias added to input. The path generator uses car axes;
    /// `sample_bias_history` can also be used directly in sensor axes.
    pub bias: [f64; 3],
    pub bias_process: BiasProcess,
    /// Square root of continuous white-noise covariance intensity. The mean
    /// over an aperture of length dt has standard deviation density/sqrt(dt).
    pub white_noise_density: [f64; 3],
}

impl AxisNoise {
    pub fn zero() -> Self {
        Self {
            bias: [0.0; 3],
            bias_process: BiasProcess::Constant,
            white_noise_density: [0.0; 3],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum VibrationNoise {
    Random { std: [f64; 3] },
    Sinusoidal { amplitude: [f64; 3], freq_hz: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct ImuNoiseModel {
    pub gyro: AxisNoise,
    pub accel: AxisNoise,
    pub gyro_vibration: Option<VibrationNoise>,
    pub accel_vibration: Option<VibrationNoise>,
}

impl ImuNoiseModel {
    pub fn zero() -> Self {
        Self {
            gyro: AxisNoise::zero(),
            accel: AxisNoise::zero(),
            gyro_vibration: None,
            accel_vibration: None,
        }
    }

    pub fn accuracy(accuracy: ImuAccuracy) -> Self {
        let d2r = D2R;
        match accuracy {
            ImuAccuracy::Low => Self {
                gyro: AxisNoise {
                    bias: [0.0; 3],
                    bias_process: BiasProcess::GaussMarkov {
                        stationary_std: [30.0 * d2r / 3600.0; 3],
                        correlation_time_s: [100.0; 3],
                    },
                    white_noise_density: [1.0 * d2r / 60.0; 3],
                },
                accel: AxisNoise {
                    bias: [0.0; 3],
                    bias_process: BiasProcess::GaussMarkov {
                        stationary_std: [5.0e-3; 3],
                        correlation_time_s: [100.0; 3],
                    },
                    white_noise_density: [0.12 / 60.0; 3],
                },
                gyro_vibration: None,
                accel_vibration: None,
            },
            ImuAccuracy::Mid => Self {
                gyro: AxisNoise {
                    bias: [0.0; 3],
                    bias_process: BiasProcess::GaussMarkov {
                        stationary_std: [10.0 * d2r / 3600.0; 3],
                        correlation_time_s: [100.0; 3],
                    },
                    white_noise_density: [0.3 * d2r / 60.0; 3],
                },
                accel: AxisNoise {
                    bias: [0.0; 3],
                    bias_process: BiasProcess::GaussMarkov {
                        stationary_std: [1.0e-3; 3],
                        correlation_time_s: [100.0; 3],
                    },
                    white_noise_density: [0.05 / 60.0; 3],
                },
                gyro_vibration: None,
                accel_vibration: None,
            },
            ImuAccuracy::High => Self {
                gyro: AxisNoise {
                    bias: [0.0; 3],
                    bias_process: BiasProcess::GaussMarkov {
                        stationary_std: [1.0 * d2r / 3600.0; 3],
                        correlation_time_s: [100.0; 3],
                    },
                    white_noise_density: [0.05 * d2r / 60.0; 3],
                },
                accel: AxisNoise {
                    bias: [0.0; 3],
                    bias_process: BiasProcess::GaussMarkov {
                        stationary_std: [2.0e-4; 3],
                        correlation_time_s: [100.0; 3],
                    },
                    white_noise_density: [0.015 / 60.0; 3],
                },
                gyro_vibration: None,
                accel_vibration: None,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GpsNoiseModel {
    pub pos_std_m: [f64; 3],
    pub vel_std_mps: [f64; 3],
}

impl GpsNoiseModel {
    pub fn accuracy(accuracy: ImuAccuracy) -> Self {
        match accuracy {
            ImuAccuracy::Low => Self {
                pos_std_m: [8.0, 8.0, 12.0],
                vel_std_mps: [0.30, 0.30, 0.50],
            },
            ImuAccuracy::Mid => Self {
                pos_std_m: [3.0, 3.0, 5.0],
                vel_std_mps: [0.10, 0.10, 0.15],
            },
            ImuAccuracy::High => Self {
                pos_std_m: [0.8, 0.8, 1.2],
                vel_std_mps: [0.03, 0.03, 0.05],
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MeasurementNoiseConfig {
    pub imu: ImuNoiseModel,
    pub gps: Option<GpsNoiseModel>,
}

impl MeasurementNoiseConfig {
    pub fn zero() -> Self {
        Self {
            imu: ImuNoiseModel::zero(),
            gps: None,
        }
    }

    pub fn accuracy(accuracy: ImuAccuracy) -> Self {
        Self {
            imu: ImuNoiseModel::accuracy(accuracy),
            gps: Some(GpsNoiseModel::accuracy(accuracy)),
        }
    }
}

impl MotionProfile {
    pub fn from_path(path: &Path) -> Result<Self> {
        Self::from_dsl(path)
    }

    pub fn from_dsl(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        Self::from_dsl_str(&text)
    }

    pub fn from_dsl_str(text: &str) -> Result<Self> {
        crate::synthetic::motion_dsl::parse_motion_dsl(text)
    }
}

pub fn generate(profile: &MotionProfile, cfg: PathGenConfig) -> Result<GeneratedPath> {
    if !cfg.imu_hz.is_finite()
        || !cfg.gnss_hz.is_finite()
        || cfg.imu_hz <= 0.0
        || cfg.gnss_hz <= 0.0
        || cfg.sim_osr == 0
    {
        bail!("invalid synthetic path generation frequencies");
    }
    let out_freq = cfg.imu_hz;
    let sim_osr = cfg.sim_osr as usize;
    let sim_freq = out_freq * cfg.sim_osr as f64;
    if !sim_freq.is_finite() {
        bail!("synthetic simulation frequency is not finite");
    }
    let dt = 1.0 / sim_freq;
    let gnss_period = (sim_freq / cfg.gnss_hz).round() as usize;
    if gnss_period == 0 {
        bail!("GNSS period rounded to zero");
    }

    // Preserve the command response time when refining the truth integration.
    let alpha = 0.9_f64.powf(1.0 / f64::from(cfg.sim_osr));
    let kp = 5.0;
    let kd = 10.0;
    let att_converge_threshold = 1.0e-4;
    let vel_converge_threshold = 1.0e-4;

    let pos_n = [
        profile.initial.lat_deg * D2R,
        profile.initial.lon_deg * D2R,
        profile.initial.height_m,
    ];
    let mut pos_delta_n = [0.0; 3];
    let mut vel_c = profile.initial.vel_car_mps;
    let mut att = [
        profile.initial.yaw_pitch_roll_deg[0] * D2R,
        profile.initial.yaw_pitch_roll_deg[1] * D2R,
        profile.initial.yaw_pitch_roll_deg[2] * D2R,
    ];
    let mut c_nc = transpose3(euler2dcm_zyx(att));
    let mut vel_n = mat3_vec(c_nc, vel_c);

    if profile
        .commands
        .iter()
        .any(|command| !command.duration_s.is_finite() || command.duration_s < 0.0)
    {
        bail!("motion command duration must be finite and nonnegative");
    }
    let sample_capacity = profile
        .commands
        .iter()
        .map(|cmd| (cmd.duration_s * out_freq).ceil() as usize)
        .sum();
    let mut imu = Vec::with_capacity(sample_capacity);
    let mut truth = Vec::with_capacity(sample_capacity);
    let mut end_truth = Vec::with_capacity(sample_capacity);
    let mut gnss = Vec::with_capacity(sample_capacity / gnss_period.max(1) + 1);

    let mut sim_count = 0usize;
    let mut att_dot = [0.0; 3];
    let mut vel_dot_c = [0.0; 3];
    let mut acc_sum = [0.0; 3];
    let mut gyro_sum = [0.0; 3];
    let mut aperture_start = None;

    for command in &profile.commands {
        let command_sim_cycles =
            (command.duration_s * out_freq * cfg.sim_osr as f64).round() as usize;
        let sim_count_max = sim_count + command_sim_cycles;
        let motion = parse_motion_command(command, att, vel_c);
        let mut att_com_filt = att;
        let mut vel_com_c_filt = vel_c;
        let mut complete = false;

        while sim_count < sim_count_max && !complete {
            if sim_count.is_multiple_of(sim_osr) {
                aperture_start = Some(trajectory_truth(
                    sim_count as f64 / sim_freq,
                    add3(pos_n, pos_delta_n),
                    vel_n,
                    att,
                ));
            }
            if command.command_type == 1 {
                att_dot = add3(scale3(att_dot, alpha), scale3(motion.att, 1.0 - alpha));
                vel_dot_c = add3(scale3(vel_dot_c, alpha), scale3(motion.vel, 1.0 - alpha));
            } else {
                att_com_filt = add3(scale3(att_com_filt, alpha), scale3(motion.att, 1.0 - alpha));
                vel_com_c_filt = add3(
                    scale3(vel_com_c_filt, alpha),
                    scale3(motion.vel, 1.0 - alpha),
                );
                vel_dot_c = div3(sub3(vel_com_c_filt, vel_c), dt);
                clamp3(&mut vel_dot_c, cfg.max_accel_mps2);

                let mut att_dot_dot = add3(
                    scale3(sub3(motion.att, att), kp),
                    scale3(scale3(att_dot, -1.0), kd),
                );
                clamp3(&mut att_dot_dot, cfg.max_angular_accel_radps2);
                att_dot = add3(att_dot, scale3(att_dot_dot, dt));
                clamp3(&mut att_dot, cfg.max_angular_rate_radps);

                if norm3(sub3(att, motion.att)) < att_converge_threshold
                    && norm3(sub3(vel_c, motion.vel)) < vel_converge_threshold
                {
                    complete = true;
                }
            }

            let sensor = calc_true_sensor_output(
                add3(pos_n, pos_delta_n),
                vel_c,
                att,
                c_nc,
                vel_dot_c,
                att_dot,
            );
            acc_sum = add3(acc_sum, sensor.accel_car_mps2);
            gyro_sum = add3(gyro_sum, sensor.gyro_car_radps);

            if command.gps_visible && sim_count.is_multiple_of(gnss_period) {
                let pos = add3(pos_n, pos_delta_n);
                gnss.push(GnssSample {
                    t_s: sim_count as f64 / sim_freq,
                    lat_deg: pos[0] / D2R,
                    lon_deg: pos[1] / D2R,
                    height_m: pos[2],
                    vel_ned_mps: vel_n,
                });
            }

            pos_delta_n = add3(pos_delta_n, scale3(sensor.pos_dot_n, dt));
            vel_c = add3(vel_c, scale3(vel_dot_c, dt));
            att = add3(att, scale3(att_dot, dt));
            c_nc = transpose3(euler2dcm_zyx(att));
            vel_n = mat3_vec(c_nc, vel_c);
            sim_count += 1;

            // Only complete apertures are sensor samples. In particular, the
            // first sample must contain sim_osr contributions, not one divided
            // by sim_osr. A partial final aperture is not relabelled as full.
            if sim_count.is_multiple_of(sim_osr) {
                let start = aperture_start
                    .take()
                    .expect("aperture starts before it ends");
                imu.push(ImuSample {
                    t_s: start.t_s,
                    gyro_car_radps: div3(gyro_sum, sim_osr as f64),
                    accel_car_mps2: div3(acc_sum, sim_osr as f64),
                });
                truth.push(start);
                end_truth.push(trajectory_truth(
                    sim_count as f64 / sim_freq,
                    add3(pos_n, pos_delta_n),
                    vel_n,
                    att,
                ));
                acc_sum = [0.0; 3];
                gyro_sum = [0.0; 3];
            }
        }

        if complete {
            att_dot = [0.0; 3];
            vel_dot_c = [0.0; 3];
        }
    }

    // A target command can finish partway through an aperture. Do not retain
    // observations that would require IMU history beyond the emitted stream.
    if let Some(last) = end_truth.last() {
        gnss.retain(|sample| sample.t_s <= last.t_s);
    } else {
        gnss.clear();
    }
    Ok(GeneratedPath {
        imu,
        gnss,
        truth,
        end_truth,
    })
}

fn trajectory_truth(
    t_s: f64,
    position: [f64; 3],
    velocity: [f64; 3],
    attitude: [f64; 3],
) -> TruthSample {
    TruthSample {
        t_s,
        lat_deg: position[0] / D2R,
        lon_deg: position[1] / D2R,
        height_m: position[2],
        vel_ned_mps: velocity,
        q_nc: euler2quat_zyx(euler_angle_range_three_axis(attitude)),
    }
}

pub fn generate_with_noise(
    profile: &MotionProfile,
    cfg: PathGenConfig,
    noise: MeasurementNoiseConfig,
    seed: u64,
) -> Result<GeneratedMeasurementSet> {
    let reference = generate(profile, cfg)?;
    add_measurement_noise(&reference, cfg.imu_hz, noise, seed)
}

pub fn add_measurement_noise(
    reference: &GeneratedPath,
    imu_hz: f64,
    noise: MeasurementNoiseConfig,
    seed: u64,
) -> Result<GeneratedMeasurementSet> {
    validate_noise(noise)?;
    if !imu_hz.is_finite() || imu_hz <= 0.0 {
        bail!("IMU frequency must be finite and positive");
    }
    if reference.imu.len() != reference.truth.len()
        || reference.imu.len() != reference.end_truth.len()
    {
        bail!("each generated IMU aperture requires start and end truth");
    }
    let dt = 1.0 / imu_hz;
    for ((imu, start), end) in reference
        .imu
        .iter()
        .zip(&reference.truth)
        .zip(&reference.end_truth)
    {
        let tolerance = 1e-10 * (1.0 + imu.t_s.abs());
        if ![imu.t_s, start.t_s, end.t_s].iter().all(|t| t.is_finite())
            || (start.t_s - imu.t_s).abs() > tolerance
            || (end.t_s - imu.t_s - dt).abs() > tolerance
        {
            bail!("synthetic truth and IMU aperture timestamps disagree");
        }
    }
    let (imu, bias_truth) = add_imu_noise(&reference.imu, imu_hz, noise.imu, seed)?;
    let gnss = if let Some(gps_noise) = noise.gps {
        add_gps_noise(&reference.gnss, gps_noise, &mut noise_rng(seed, 7))
    } else {
        reference.gnss.clone()
    };
    Ok(GeneratedMeasurementSet {
        reference: reference.clone(),
        imu,
        gnss,
        bias_truth,
    })
}

fn add_imu_noise(
    reference: &[ImuSample],
    imu_hz: f64,
    noise: ImuNoiseModel,
    seed: u64,
) -> Result<(Vec<ImuSample>, Vec<ImuBiasTruth>)> {
    // Fixed independent streams keep paired experiments aligned: enabling gyro
    // drift cannot silently replace GNSS or accelerometer white samples.
    let gyro_bias =
        sample_bias_history(noise.gyro, reference.len(), imu_hz, &mut noise_rng(seed, 1))?;
    let accel_bias = sample_bias_history(
        noise.accel,
        reference.len(),
        imu_hz,
        &mut noise_rng(seed, 2),
    )?;
    let mut gyro_white_rng = noise_rng(seed, 3);
    let mut accel_white_rng = noise_rng(seed, 4);
    let mut gyro_vibration_rng = noise_rng(seed, 5);
    let mut accel_vibration_rng = noise_rng(seed, 6);
    let dt = 1.0 / imu_hz;
    let noise_scale = imu_hz.sqrt();
    let gyro_sine_phase = random_phase(noise.gyro_vibration, &mut gyro_vibration_rng);
    let accel_sine_phase = random_phase(noise.accel_vibration, &mut accel_vibration_rng);
    let mut measured = Vec::with_capacity(reference.len());
    let mut bias_truth = Vec::with_capacity(reference.len());
    for ((sample, gyro_bias), accel_bias) in reference.iter().zip(gyro_bias).zip(accel_bias) {
        let mut gyro = sample.gyro_car_radps;
        let mut accel = sample.accel_car_mps2;
        for axis in 0..3 {
            gyro[axis] += gyro_bias.mean[axis]
                + noise.gyro.white_noise_density[axis] * noise_scale * randn(&mut gyro_white_rng)
                + vibration(
                    noise.gyro_vibration,
                    axis,
                    sample.t_s,
                    dt,
                    gyro_sine_phase,
                    &mut gyro_vibration_rng,
                );
            accel[axis] += accel_bias.mean[axis]
                + noise.accel.white_noise_density[axis] * noise_scale * randn(&mut accel_white_rng)
                + vibration(
                    noise.accel_vibration,
                    axis,
                    sample.t_s,
                    dt,
                    accel_sine_phase,
                    &mut accel_vibration_rng,
                );
        }
        measured.push(ImuSample {
            t_s: sample.t_s,
            gyro_car_radps: gyro,
            accel_car_mps2: accel,
        });
        bias_truth.push(ImuBiasTruth {
            start_t_s: sample.t_s,
            end_t_s: sample.t_s + dt,
            gyro_start_car_radps: gyro_bias.start,
            gyro_end_car_radps: gyro_bias.end,
            gyro_mean_car_radps: gyro_bias.mean,
            accel_start_car_mps2: accel_bias.start,
            accel_end_car_mps2: accel_bias.end,
            accel_mean_car_mps2: accel_bias.mean,
        });
    }
    Ok((measured, bias_truth))
}

fn add_gps_noise(
    reference: &[GnssSample],
    noise: GpsNoiseModel,
    rng: &mut StdRng,
) -> Vec<GnssSample> {
    if reference.is_empty() {
        return Vec::new();
    }
    reference
        .iter()
        .map(|sample| {
            let earth = geo_param([
                sample.lat_deg.to_radians(),
                sample.lon_deg.to_radians(),
                sample.height_m,
            ]);
            let lat_std_deg = (noise.pos_std_m[0] / (earth.rm + sample.height_m)).to_degrees();
            let lon_std_deg =
                (noise.pos_std_m[1] / (earth.rn + sample.height_m) / earth.cl).to_degrees();
            let mut vel = sample.vel_ned_mps;
            for (axis, v) in vel.iter_mut().enumerate() {
                *v += noise.vel_std_mps[axis] * randn(rng);
            }
            GnssSample {
                t_s: sample.t_s,
                lat_deg: sample.lat_deg + lat_std_deg * randn(rng),
                lon_deg: sample.lon_deg + lon_std_deg * randn(rng),
                height_m: sample.height_m + noise.pos_std_m[2] * randn(rng),
                vel_ned_mps: vel,
            }
        })
        .collect()
}

/// Physical bias at both ends of one aperture and its mean over that aperture.
/// All values use the axes/units of the supplied `AxisNoise::bias`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiasInterval {
    pub start: [f64; 3],
    pub mean: [f64; 3],
    pub end: [f64; 3],
}

/// Sample a complete bias history for equal physical apertures. Element i spans
/// `[i / sample_rate_hz, (i + 1) / sample_rate_hz]`; the caller owns the absolute
/// time origin. This helper adds no white measurement noise and does not use
/// `white_noise_density`. Supplying a separate RNG keeps the bias realization
/// independent of receiver and white measurement noise.
pub fn sample_bias_history(
    noise: AxisNoise,
    sample_count: usize,
    sample_rate_hz: f64,
    rng: &mut StdRng,
) -> Result<Vec<BiasInterval>> {
    validate_axis_noise(noise)?;
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        bail!("bias sample rate must be finite and positive");
    }
    let dt = 1.0 / sample_rate_hz;
    let mut drift = [0.0; 3];
    let mut history = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        let previous = add3(noise.bias, drift);
        let mean = add3(
            noise.bias,
            advance_bias(&mut drift, noise.bias_process, dt, rng),
        );
        let end = add3(noise.bias, drift);
        history.push(BiasInterval {
            // Independent offsets jump at the aperture boundary. Its start is
            // the value after that jump; continuity is only a Brownian/OU or
            // constant-bias property. The end precedes the next such jump.
            start: if matches!(noise.bias_process, BiasProcess::Independent { .. }) {
                end
            } else {
                previous
            },
            mean,
            end,
        });
    }
    Ok(history)
}

/// Advance a drift process and return its physical interval mean. Brownian and
/// OU endpoint/mean draws share their actual covariance, not independent noise.
fn advance_bias(state: &mut [f64; 3], process: BiasProcess, dt: f64, rng: &mut StdRng) -> [f64; 3] {
    let mut mean = [0.0; 3];
    for axis in 0..3 {
        match process {
            BiasProcess::Constant => {
                mean[axis] = state[axis];
            }
            BiasProcess::RandomWalk { density } => {
                let increment = density[axis] * dt.sqrt() * randn(rng);
                let bridge_mean = density[axis] * (dt / 12.0).sqrt() * randn(rng);
                mean[axis] = state[axis] + 0.5 * increment + bridge_mean;
                state[axis] += increment;
            }
            BiasProcess::GaussMarkov {
                stationary_std,
                correlation_time_s,
            } => {
                let x = dt / correlation_time_s[axis];
                let one_minus_decay = -(-x).exp_m1();
                let endpoint_variance = stationary_std[axis].powi(2) * -(-2.0 * x).exp_m1();
                let mean_variance = stationary_std[axis].powi(2) * ou_mean_variance_ratio(x);
                let covariance = stationary_std[axis].powi(2) * one_minus_decay.powi(2) / x;
                let endpoint_noise = endpoint_variance.sqrt() * randn(rng);
                let weight = if endpoint_variance > 0.0 {
                    covariance / endpoint_variance
                } else {
                    0.0
                };
                let independent_variance = (mean_variance - weight * covariance).max(0.0);
                mean[axis] = state[axis] * one_minus_decay / x
                    + weight * endpoint_noise
                    + independent_variance.sqrt() * randn(rng);
                state[axis] = state[axis] * (-x).exp() + endpoint_noise;
            }
            BiasProcess::Independent { std } => {
                state[axis] = std[axis] * randn(rng);
                mean[axis] = state[axis];
            }
        }
    }
    mean
}

// Variance of an OU interval mean conditional on a fixed starting state,
// divided by its stationary variance. The series avoids cancellation for
// sample intervals much shorter than the correlation time.
fn ou_mean_variance_ratio(x: f64) -> f64 {
    if x < 0.01 {
        x * (2.0 / 3.0 + x * (-0.5 + x * (7.0 / 30.0 + x * (-1.0 / 12.0 + x * 31.0 / 1260.0))))
    } else {
        2.0 * (x + 2.0 * (-x).exp_m1() - 0.5 * (-2.0 * x).exp_m1()) / (x * x)
    }
}

fn noise_rng(seed: u64, stream: u64) -> StdRng {
    // SplitMix64 mixing makes stable named streams from a single replay seed.
    let mut value = seed.wrapping_add(0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(stream));
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    StdRng::seed_from_u64(value ^ (value >> 31))
}

fn std_valid(values: [f64; 3]) -> bool {
    values.iter().all(|v| v.is_finite() && *v >= 0.0)
}

fn validate_axis_noise(axis: AxisNoise) -> Result<()> {
    let process_valid = match axis.bias_process {
        BiasProcess::Constant => true,
        BiasProcess::RandomWalk { density } => std_valid(density),
        BiasProcess::Independent { std } => std_valid(std),
        BiasProcess::GaussMarkov {
            stationary_std,
            correlation_time_s,
        } => {
            std_valid(stationary_std)
                && correlation_time_s.iter().all(|v| v.is_finite() && *v > 0.0)
        }
    };
    if !axis.bias.iter().all(|v| v.is_finite())
        || !std_valid(axis.white_noise_density)
        || !process_valid
    {
        bail!("invalid synthetic IMU bias or noise process");
    }
    Ok(())
}

fn validate_noise(noise: MeasurementNoiseConfig) -> Result<()> {
    validate_axis_noise(noise.imu.gyro)?;
    validate_axis_noise(noise.imu.accel)?;
    if noise
        .gps
        .is_some_and(|g| !std_valid(g.pos_std_m) || !std_valid(g.vel_std_mps))
    {
        bail!("invalid synthetic GNSS standard deviation");
    }
    for model in [noise.imu.gyro_vibration, noise.imu.accel_vibration]
        .into_iter()
        .flatten()
    {
        let valid = match model {
            VibrationNoise::Random { std } => std_valid(std),
            VibrationNoise::Sinusoidal { amplitude, freq_hz } => {
                amplitude.iter().all(|v| v.is_finite()) && freq_hz.is_finite() && freq_hz >= 0.0
            }
        };
        if !valid {
            bail!("invalid synthetic vibration model");
        }
    }
    Ok(())
}

fn vibration(
    model: Option<VibrationNoise>,
    axis: usize,
    t_s: f64,
    duration_s: f64,
    sine_phase: [f64; 3],
    rng: &mut StdRng,
) -> f64 {
    match model {
        Some(VibrationNoise::Random { std }) => std[axis] * randn(rng),
        Some(VibrationNoise::Sinusoidal { amplitude, freq_hz }) => {
            let half_aperture_angle = std::f64::consts::PI * freq_hz * duration_s;
            let mean_scale = if half_aperture_angle == 0.0 {
                1.0
            } else {
                half_aperture_angle.sin() / half_aperture_angle
            };
            amplitude[axis]
                * mean_scale
                * (2.0 * std::f64::consts::PI * freq_hz * (t_s + 0.5 * duration_s)
                    + sine_phase[axis])
                    .sin()
        }
        None => 0.0,
    }
}

fn random_phase(model: Option<VibrationNoise>, rng: &mut StdRng) -> [f64; 3] {
    if matches!(model, Some(VibrationNoise::Sinusoidal { .. })) {
        [
            rng.random::<f64>() * 2.0 * std::f64::consts::PI,
            rng.random::<f64>() * 2.0 * std::f64::consts::PI,
            rng.random::<f64>() * 2.0 * std::f64::consts::PI,
        ]
    } else {
        [0.0; 3]
    }
}

fn randn(rng: &mut StdRng) -> f64 {
    let u1 = rng.random::<f64>().clamp(f64::MIN_POSITIVE, 1.0);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[derive(Clone, Copy, Debug)]
struct ParsedMotion {
    att: [f64; 3],
    vel: [f64; 3],
}

fn parse_motion_command(command: &MotionCommand, att: [f64; 3], vel: [f64; 3]) -> ParsedMotion {
    let cmd_att = [
        command.yaw_pitch_roll_cmd_deg[0] * D2R,
        command.yaw_pitch_roll_cmd_deg[1] * D2R,
        command.yaw_pitch_roll_cmd_deg[2] * D2R,
    ];
    let cmd_vel = command.car_cmd;
    match command.command_type {
        1 | 2 => ParsedMotion {
            att: cmd_att,
            vel: cmd_vel,
        },
        3 => ParsedMotion {
            att: add3(att, cmd_att),
            vel: add3(vel, cmd_vel),
        },
        4 => ParsedMotion {
            att: cmd_att,
            vel: add3(vel, cmd_vel),
        },
        5 => ParsedMotion {
            att: add3(att, cmd_att),
            vel: cmd_vel,
        },
        _ => ParsedMotion {
            att: cmd_att,
            vel: cmd_vel,
        },
    }
}

#[derive(Clone, Copy, Debug)]
struct SensorOutput {
    accel_car_mps2: [f64; 3],
    gyro_car_radps: [f64; 3],
    pos_dot_n: [f64; 3],
}

fn calc_true_sensor_output(
    pos_n: [f64; 3],
    vel_c: [f64; 3],
    att: [f64; 3],
    c_nc: [[f64; 3]; 3],
    vel_dot_c: [f64; 3],
    att_dot: [f64; 3],
) -> SensorOutput {
    let vel_n = mat3_vec(c_nc, vel_c);
    let earth = geo_param(pos_n);
    let rm_effective = earth.rm + pos_n[2];
    let rn_effective = earth.rn + pos_n[2];
    let gravity = [0.0, 0.0, earth.g];
    let w_en_n = [
        vel_n[1] / rn_effective,
        -vel_n[0] / rm_effective,
        -vel_n[1] * earth.sl / earth.cl / rn_effective,
    ];
    let w_ie_n = [earth.w_ie * earth.cl, 0.0, -earth.w_ie * earth.sl];

    let (sh, ch) = att[0].sin_cos();
    let w_nc_n = [
        -sh * att_dot[1] + c_nc[0][0] * att_dot[2],
        ch * att_dot[1] + c_nc[1][0] * att_dot[2],
        att_dot[0] + c_nc[2][0] * att_dot[2],
    ];
    let _vel_dot_n = add3(mat3_vec(c_nc, vel_dot_c), cross3(w_nc_n, vel_n));
    let pos_dot_n = [
        vel_n[0] / rm_effective,
        vel_n[1] / rn_effective / earth.cl,
        -vel_n[2],
    ];

    let c_cn = transpose3(c_nc);
    let gyro = mat3_vec(c_cn, add3(add3(w_nc_n, w_en_n), w_ie_n));
    let w_ie_c = mat3_vec(c_cn, w_ie_n);
    let acc = sub3(
        add3(vel_dot_c, cross3(add3(w_ie_c, gyro), vel_c)),
        mat3_vec(c_cn, gravity),
    );
    SensorOutput {
        accel_car_mps2: acc,
        gyro_car_radps: gyro,
        pos_dot_n,
    }
}

#[derive(Clone, Copy, Debug)]
struct GeoParam {
    rm: f64,
    rn: f64,
    g: f64,
    sl: f64,
    cl: f64,
    w_ie: f64,
}

fn geo_param(pos: [f64; 3]) -> GeoParam {
    let normal_gravity = 9.7803253359;
    let k = 0.00193185265241;
    let m = 0.00344978650684;
    let sl = pos[0].sin();
    let cl = pos[0].cos();
    let sl_sqr = sl * sl;
    let h = pos[2];
    let sqrt_term = (1.0 - E_SQR * sl_sqr).sqrt();
    let rm = (RE * (1.0 - E_SQR)) / (sqrt_term * (1.0 - E_SQR * sl_sqr));
    let rn = RE / sqrt_term;
    let g1 = normal_gravity * (1.0 + k * sl_sqr) / sqrt_term;
    let g = g1
        * (1.0 - (2.0 / RE) * (1.0 + FLATTENING + m - 2.0 * FLATTENING * sl_sqr) * h
            + 3.0 * h * h / RE / RE);
    GeoParam {
        rm,
        rn,
        g,
        sl,
        cl,
        w_ie: W_IE,
    }
}

fn euler2dcm_zyx(angles: [f64; 3]) -> [[f64; 3]; 3] {
    // The path model uses navigation-to-car coordinates; quaternion output
    // below uses the inverse car-to-navigation convention.
    UnitQuaternion::<f64>::from_euler_zyx(angles[2], angles[1], angles[0])
        .map(|q| q.matrix().T().to_rows())
        .unwrap_or([[f64::NAN; 3]; 3])
}

fn euler2quat_zyx(angles: [f64; 3]) -> [f64; 4] {
    UnitQuaternion::<f64>::from_euler_zyx(angles[2], angles[1], angles[0])
        .map(|q| q.quaternion().into_array())
        .unwrap_or([f64::NAN; 4])
}

fn euler_angle_range_three_axis(angles: [f64; 3]) -> [f64; 3] {
    let half_pi = 0.5 * std::f64::consts::PI;
    let mut a1 = angles[0];
    let mut a2 = angle_range_pi(angles[1]);
    let mut a3 = angles[2];
    if a2 > half_pi {
        a2 = std::f64::consts::PI - a2;
        a1 += std::f64::consts::PI;
        a3 += std::f64::consts::PI;
    } else if a2 < -half_pi {
        a2 = -std::f64::consts::PI - a2;
        a1 += std::f64::consts::PI;
        a3 += std::f64::consts::PI;
    }
    [angle_range_pi(a1), a2, angle_range_pi(a3)]
}

fn angle_range_pi(x: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut out = x % two_pi;
    if out > std::f64::consts::PI {
        out -= two_pi;
    }
    out
}

fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    (Matrix::from_rows(m) * Vector::from_array(v)).into_array()
}

fn transpose3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    Matrix::from_rows(m).T().to_rows()
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    (Vector::from_array(a) + Vector::from_array(b)).into_array()
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    (Vector::from_array(a) - Vector::from_array(b)).into_array()
}

fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    (Vector::from_array(v) * s).into_array()
}

fn div3(v: [f64; 3], s: f64) -> [f64; 3] {
    (Vector::from_array(v) / s).into_array()
}

fn norm3(v: [f64; 3]) -> f64 {
    Vector::from_array(v).norm()
}

fn clamp3(v: &mut [f64; 3], limit: f64) {
    for value in v {
        *value = value.clamp(-limit, limit);
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    Vector::from_array(a)
        .cross(&Vector::from_array(b))
        .into_array()
}

#[cfg(test)]
mod tests;
