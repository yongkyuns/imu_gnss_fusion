//! Independent physical truth for the host angular-acceleration experiment.
//!
//! Corrected inertial sensor rate obeys d(omega)=alpha dt and
//! d(alpha)=sqrt(q_j) dW. Initial omega and alpha are independent N(0,I),
//! independent of the caller's navigation-prior draw. Exact Gaussian endpoint
//! and rate-integral functionals are sampled on a fine physical mesh. Gyro
//! aperture means are sums of those integrals, never endpoint averages.
//!
//! Between mesh nodes, navigation follows the conditional-mean quartic rate
//! bridge with independent f64 RK4. Residual Brownian bridge fluctuations are
//! omitted inside each microcell. Paired coarse/fine integrations use the SAME
//! endpoint/integral draws and quantify this finite-mesh approximation together
//! with integration error. These exact linear functionals do not make nonlinear
//! navigation or its error distribution exactly Gaussian.
//!
//! The physical sensor-frame force is a fixed caller-supplied command. It never
//! depends on the sampled truth or a filter estimate. No sensor measurement
//! noise, production prediction, or candidate process code is used here.

use crate::synthetic::rigid_body::{PointKinematics, effective_gravity_ecef};
use anyhow::{Context, Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Serialize;

const EARTH_RATE: [f64; 3] = [0.0, 0.0, 7.292_115e-5];
/// Same fixed horizontal lever as the controlled consistency receiver.
pub const ANTENNA_FIXED_CAR_M: [f64; 3] = [0.7, 0.2, 0.0];
pub const TRUTH_CONTRACT: &str = "Independent corrected inertial sensor omega/alpha with N(0,I) initial laws and white angular jerk; exact Gaussian mesh endpoint/integral samples and exact macro gyro means; fixed physical sensor force; conditional-mean quartic microbridges and independent f64 RK4 navigation; paired half/full truth-mesh refinement on the same draws. Finite-mesh nonlinear truth, not an exact Gaussian navigation null.";

#[derive(Clone, Copy, Debug, Serialize)]
pub struct MatchedTruthConfig {
    pub imu_hz: u16,
    pub duration_s: u16,
    /// White angular-jerk intensity, rad^2/s^5, independently per sensor axis.
    pub jerk_density: f64,
    /// Physical 2 Hz receiver epoch precedes its half-second boundary by this.
    pub gnss_phase_s: f64,
    /// Fine mesh rate; the paired coarse mesh uses half this rate.
    pub truth_hz: u32,
    /// Deterministic command, m/s^2, held for the complete trial in sensor axes.
    pub specific_force_sensor_mps2: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct MatchedGnssTruth {
    pub epoch_s: f64,
    pub point: PointKinematics,
    pub nav: [f64; 23],
    /// Instantaneous corrected inertial rate in sensor axes, rad/s.
    pub rate: [f64; 3],
    /// Component derivative of that sensor rate, rad/s^2.
    pub alpha: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct MatchedApertureTruth {
    pub start_s: f64,
    pub end_s: f64,
    pub mean_specific_force: [f64; 3],
    /// Exact physical aperture average, before physical bias or sensor noise.
    pub mean_rate: [f64; 3],
    pub end_nav: [f64; 23],
    pub end_rate: [f64; 3],
    pub end_alpha: [f64; 3],
    pub gnss: Option<MatchedGnssTruth>,
}

#[derive(Clone, Debug, Serialize)]
pub struct TruthRefinement {
    pub fine_hz: u32,
    pub coarse_hz: u32,
    pub compared_epochs: usize,
    pub same_physical_endpoint_and_integral_draws: bool,
    pub shared_exact_aperture_means: bool,
    pub max_position_difference_m: f64,
    pub max_velocity_difference_mps: f64,
    pub max_rotation_difference_rad: f64,
    pub final_position_difference_m: f64,
    pub final_velocity_difference_mps: f64,
    pub final_rotation_difference_rad: f64,
    pub compared_gnss_epochs: usize,
    pub max_gnss_position_difference_m: f64,
    pub max_gnss_velocity_difference_mps: f64,
    pub max_gnss_acceleration_difference_mps2: f64,
}

#[derive(Clone, Debug)]
pub struct MatchedTruth {
    pub config: MatchedTruthConfig,
    pub motion_seed: u64,
    pub initial_nav: [f64; 23],
    pub initial_rate: [f64; 3],
    pub initial_alpha: [f64; 3],
    pub apertures: Vec<MatchedApertureTruth>,
    pub refinement: TruthRefinement,
}

/// Draw truth around a FIXED nominal navigation reference. Rotations use exact
/// left SO(3) injection in the existing ECEF attitude / car mounting coordinates.
/// Bias entries retain the additive correction convention, not physical bias.
pub fn sample_navigation_truth(
    reference: [f64; 23],
    prior_std: [f64; 21],
    seed: u64,
) -> Result<[f64; 23]> {
    ensure!(
        reference.iter().all(|x| x.is_finite())
            && prior_std.iter().all(|x| x.is_finite() && *x >= 0.0),
        "invalid navigation truth prior"
    );
    let mut normal = Normals::new(seed);
    let error = std::array::from_fn(|i| prior_std[i] * normal.next());
    inject_navigation_truth(reference, error)
}

/// A fixed force command supporting the specified reference's gravity and
/// Coriolis acceleration. Call ONCE on the fixed reference before truth draws;
/// passing sampled poses repeatedly would introduce undeclared state feedback.
pub fn supporting_specific_force(reference: [f64; 23]) -> Result<[f64; 3]> {
    ensure!(
        reference.iter().all(|x| x.is_finite()),
        "invalid force reference"
    );
    let position = reference[0..3].try_into().unwrap();
    let velocity = reference[3..6].try_into().unwrap();
    let q = unit_quaternion(reference[6..10].try_into().unwrap())?;
    let gravity = effective_gravity_ecef(position).context("invalid gravity reference")?;
    Ok(rotate(
        conjugate(q),
        sub(scale(cross(EARTH_RATE, velocity), 2.0), gravity),
    ))
}

fn inject_navigation_truth(reference: [f64; 23], error: [f64; 21]) -> Result<[f64; 23]> {
    let mut truth = reference;
    for i in 0..6 {
        truth[i] += error[i];
        truth[10 + i] += error[9 + i];
    }
    let attitude = multiply_quaternion(
        rotation_exp(error[6..9].try_into().unwrap()),
        unit_quaternion(reference[6..10].try_into().unwrap())?,
    );
    let mount = multiply_quaternion(
        rotation_exp(error[15..18].try_into().unwrap()),
        unit_quaternion(reference[16..20].try_into().unwrap())?,
    );
    truth[6..10].copy_from_slice(&unit_quaternion(attitude)?);
    truth[16..20].copy_from_slice(&unit_quaternion(mount)?);
    for i in 0..3 {
        truth[20 + i] += error[18 + i];
    }
    Ok(truth)
}

struct Normals {
    rng: StdRng,
    spare: Option<f64>,
}

impl Normals {
    fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            spare: None,
        }
    }

    fn next(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let radius = (-2.0 * (1.0 - self.rng.random::<f64>()).ln()).sqrt();
        let (sine, cosine) = (std::f64::consts::TAU * self.rng.random::<f64>()).sin_cos();
        self.spare = Some(radius * sine);
        radius * cosine
    }
}

#[derive(Clone, Copy, Debug)]
struct Motion {
    rate: [f64; 3],
    alpha: [f64; 3],
}

/// Independent Legendre-kernel construction. The kernels for acceleration,
/// rate and its integral are 1, (h-s), and (h-s)^2/2 on [0,h]. Orthogonalizing
/// these three polynomials gives the factors below. This imports no estimator
/// covariance or process-factor routine.
fn jerk_functionals(h: f64, density: f64, z: [f64; 3]) -> [f64; 3] {
    let acceleration_scale = (density * h).sqrt();
    [
        acceleration_scale * z[0],
        acceleration_scale * h * (0.5 * z[0] + z[1] / 12.0_f64.sqrt()),
        acceleration_scale
            * h
            * h
            * (z[0] / 6.0 + z[1] / 48.0_f64.sqrt() + z[2] / 720.0_f64.sqrt()),
    ]
}

fn sample_cell(start: Motion, h: f64, density: f64, normal: &mut Normals) -> (Motion, [f64; 3]) {
    let mut end = start;
    let mut integral = [0.0; 3];
    for (axis, value) in integral.iter_mut().enumerate() {
        // All three normals are drawn even for the zero-jerk control.
        let noise = jerk_functionals(h, density, std::array::from_fn(|_| normal.next()));
        end.alpha[axis] = start.alpha[axis] + noise[0];
        end.rate[axis] = start.rate[axis] + h * start.alpha[axis] + noise[1];
        *value = h * start.rate[axis] + 0.5 * h * h * start.alpha[axis] + noise[2];
    }
    (end, integral)
}

#[derive(Clone, Copy, Debug)]
struct RateBridge {
    start: Motion,
    h: f64,
    quadratic: [f64; 3],
    cubic: [f64; 3],
    quartic: [f64; 3],
}

impl RateBridge {
    fn new(start: Motion, end: Motion, integral: [f64; 3], h: f64) -> Self {
        let mut bridge = Self {
            start,
            h,
            quadratic: [0.0; 3],
            cubic: [0.0; 3],
            quartic: [0.0; 3],
        };
        for (axis, &value) in integral.iter().enumerate() {
            let d = end.rate[axis] - start.rate[axis] - h * start.alpha[axis];
            let e = h * (end.alpha[axis] - start.alpha[axis]);
            let f = value / h - start.rate[axis] - 0.5 * h * start.alpha[axis];
            // Five constraints: rate and derivative at both ends, and integral.
            // This is the integrated-Brownian conditional-mean quartic.
            bridge.quadratic[axis] = -12.0 * d + 1.5 * e + 30.0 * f;
            bridge.cubic[axis] = 28.0 * d - 4.0 * e - 60.0 * f;
            bridge.quartic[axis] = -15.0 * d + 2.5 * e + 30.0 * f;
        }
        bridge
    }

    fn rate(self, fraction: f64) -> [f64; 3] {
        std::array::from_fn(|i| {
            self.start.rate[i]
                + self.h * self.start.alpha[i] * fraction
                + fraction
                    * fraction
                    * (self.quadratic[i] + fraction * (self.cubic[i] + fraction * self.quartic[i]))
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Body {
    // Keep integration increments local to avoid accumulating ECEF roundoff.
    displacement: [f64; 3],
    velocity: [f64; 3],
    q_es: [f64; 4],
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn scale(a: [f64; 3], value: f64) -> [f64; 3] {
    a.map(|x| x * value)
}
fn norm(a: [f64; 3]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn conjugate(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}
fn multiply_quaternion(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}
fn unit_quaternion(q: [f64; 4]) -> Result<[f64; 4]> {
    let length = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    ensure!(
        length.is_finite() && length > 0.0,
        "invalid truth quaternion"
    );
    Ok(q.map(|x| x / length))
}
fn rotation_exp(angle: [f64; 3]) -> [f64; 4] {
    let length = norm(angle);
    let factor = if length < 1e-8 {
        0.5 - length * length / 48.0
    } else {
        (0.5 * length).sin() / length
    };
    [
        (0.5 * length).cos(),
        factor * angle[0],
        factor * angle[1],
        factor * angle[2],
    ]
}
fn rotate(q: [f64; 4], vector: [f64; 3]) -> [f64; 3] {
    let qv = [q[1], q[2], q[3]];
    let twice = scale(cross(qv, vector), 2.0);
    add(vector, add(scale(twice, q[0]), cross(qv, twice)))
}

fn offset_body(body: Body, derivative: Body, dt: f64) -> Body {
    Body {
        displacement: add(body.displacement, scale(derivative.displacement, dt)),
        velocity: add(body.velocity, scale(derivative.velocity, dt)),
        q_es: std::array::from_fn(|i| body.q_es[i] + dt * derivative.q_es[i]),
    }
}

fn body_derivative(body: Body, origin: [f64; 3], force: [f64; 3], omega: [f64; 3]) -> Result<Body> {
    let q = unit_quaternion(body.q_es)?;
    let gravity = effective_gravity_ecef(add(origin, body.displacement))
        .context("invalid position in independent truth gravity")?;
    let right = multiply_quaternion(body.q_es, [0.0, omega[0], omega[1], omega[2]]);
    let left = multiply_quaternion(
        [0.0, EARTH_RATE[0], EARTH_RATE[1], EARTH_RATE[2]],
        body.q_es,
    );
    Ok(Body {
        displacement: body.velocity,
        velocity: sub(
            add(rotate(q, force), gravity),
            scale(cross(EARTH_RATE, body.velocity), 2.0),
        ),
        q_es: std::array::from_fn(|i| 0.5 * (right[i] - left[i])),
    })
}

fn integrate_body(
    body: Body,
    origin: [f64; 3],
    force: [f64; 3],
    bridge: RateBridge,
) -> Result<Body> {
    let h = bridge.h;
    let k1 = body_derivative(body, origin, force, bridge.rate(0.0))?;
    let k2 = body_derivative(
        offset_body(body, k1, h * 0.5),
        origin,
        force,
        bridge.rate(0.5),
    )?;
    let k3 = body_derivative(
        offset_body(body, k2, h * 0.5),
        origin,
        force,
        bridge.rate(0.5),
    )?;
    let k4 = body_derivative(offset_body(body, k3, h), origin, force, bridge.rate(1.0))?;
    let total = Body {
        displacement: std::array::from_fn(|i| {
            (k1.displacement[i]
                + 2.0 * k2.displacement[i]
                + 2.0 * k3.displacement[i]
                + k4.displacement[i])
                / 6.0
        }),
        velocity: std::array::from_fn(|i| {
            (k1.velocity[i] + 2.0 * k2.velocity[i] + 2.0 * k3.velocity[i] + k4.velocity[i]) / 6.0
        }),
        q_es: std::array::from_fn(|i| {
            (k1.q_es[i] + 2.0 * k2.q_es[i] + 2.0 * k3.q_es[i] + k4.q_es[i]) / 6.0
        }),
    };
    let mut end = offset_body(body, total, h);
    end.q_es = unit_quaternion(end.q_es)?;
    ensure!(
        end.displacement
            .iter()
            .chain(&end.velocity)
            .all(|v| v.is_finite()),
        "nonfinite independent truth integration"
    );
    Ok(end)
}

fn navigation_truth(initial: &[f64; 23], body: Body) -> [f64; 23] {
    let mut truth = *initial;
    for (position, displacement) in truth.iter_mut().take(3).zip(body.displacement) {
        *position += displacement;
    }
    truth[3..6].copy_from_slice(&body.velocity);
    truth[6..10].copy_from_slice(&body.q_es);
    truth
}

fn receiver_truth(
    initial: &[f64; 23],
    body: Body,
    motion: Motion,
    force: [f64; 3],
    epoch_s: f64,
) -> Result<MatchedGnssTruth> {
    let nav = navigation_truth(initial, body);
    let mount = initial[16..20].try_into().unwrap();
    let lever_car = [ANTENNA_FIXED_CAR_M[0], ANTENNA_FIXED_CAR_M[1], -initial[21]];
    let lever_e = rotate(body.q_es, rotate(conjugate(mount), lever_car));
    let omega_e = sub(rotate(body.q_es, motion.rate), EARTH_RATE);
    // alpha is the derivative of inertial rate COMPONENTS in sensor axes.
    // Thus d(omega_e)/dt includes omega_e cross Earth rate as well as C*alpha.
    let angular_derivative_e = add(rotate(body.q_es, motion.alpha), cross(omega_e, EARTH_RATE));
    let origin = initial[0..3].try_into().unwrap();
    let acceleration = body_derivative(body, origin, force, motion.rate)?.velocity;
    Ok(MatchedGnssTruth {
        epoch_s,
        point: PointKinematics {
            position_ecef_m: add(nav[0..3].try_into().unwrap(), lever_e),
            velocity_ecef_mps: add(body.velocity, cross(omega_e, lever_e)),
            acceleration_ecef_mps2: add(
                acceleration,
                add(
                    cross(angular_derivative_e, lever_e),
                    cross(omega_e, cross(omega_e, lever_e)),
                ),
            ),
        },
        nav,
        rate: motion.rate,
        alpha: motion.alpha,
    })
}

impl TruthRefinement {
    fn new(fine_hz: u32) -> Self {
        Self {
            fine_hz,
            coarse_hz: fine_hz / 2,
            compared_epochs: 0,
            same_physical_endpoint_and_integral_draws: true,
            shared_exact_aperture_means: true,
            max_position_difference_m: 0.0,
            max_velocity_difference_mps: 0.0,
            max_rotation_difference_rad: 0.0,
            final_position_difference_m: 0.0,
            final_velocity_difference_mps: 0.0,
            final_rotation_difference_rad: 0.0,
            compared_gnss_epochs: 0,
            max_gnss_position_difference_m: 0.0,
            max_gnss_velocity_difference_mps: 0.0,
            max_gnss_acceleration_difference_mps2: 0.0,
        }
    }

    fn observe(&mut self, fine: Body, coarse: Body) {
        self.compared_epochs += 1;
        self.final_position_difference_m = norm(sub(fine.displacement, coarse.displacement));
        self.final_velocity_difference_mps = norm(sub(fine.velocity, coarse.velocity));
        let relative = multiply_quaternion(fine.q_es, conjugate(coarse.q_es));
        self.final_rotation_difference_rad =
            2.0 * norm(relative[1..4].try_into().unwrap()).atan2(relative[0].abs());
        self.max_position_difference_m = self
            .max_position_difference_m
            .max(self.final_position_difference_m);
        self.max_velocity_difference_mps = self
            .max_velocity_difference_mps
            .max(self.final_velocity_difference_mps);
        self.max_rotation_difference_rad = self
            .max_rotation_difference_rad
            .max(self.final_rotation_difference_rad);
    }

    fn observe_receiver(&mut self, fine: &MatchedGnssTruth, coarse: &MatchedGnssTruth) {
        self.compared_gnss_epochs += 1;
        self.max_gnss_position_difference_m = self.max_gnss_position_difference_m.max(norm(sub(
            fine.point.position_ecef_m,
            coarse.point.position_ecef_m,
        )));
        self.max_gnss_velocity_difference_mps = self.max_gnss_velocity_difference_mps.max(norm(
            sub(fine.point.velocity_ecef_mps, coarse.point.velocity_ecef_mps),
        ));
        self.max_gnss_acceleration_difference_mps2 =
            self.max_gnss_acceleration_difference_mps2.max(norm(sub(
                fine.point.acceleration_ecef_mps2,
                coarse.point.acceleration_ecef_mps2,
            )));
    }
}

/// Generate one physical trial without any sensor noise or filter access.
/// The supplied initial navigation state is the sampled truth, while the force
/// in config must be a deterministic command chosen before that draw.
pub fn generate_matched_truth(
    initial_nav: [f64; 23],
    motion_seed: u64,
    config: MatchedTruthConfig,
) -> Result<MatchedTruth> {
    let mut normal = Normals::new(motion_seed);
    let initial_motion = Motion {
        rate: std::array::from_fn(|_| normal.next()),
        alpha: std::array::from_fn(|_| normal.next()),
    };
    generate_with_initial_motion(
        initial_nav,
        motion_seed,
        config,
        initial_motion,
        &mut normal,
    )
}

fn generate_with_initial_motion(
    mut initial_nav: [f64; 23],
    motion_seed: u64,
    config: MatchedTruthConfig,
    initial_motion: Motion,
    normal: &mut Normals,
) -> Result<MatchedTruth> {
    ensure!(
        config.imu_hz >= 2 && config.imu_hz.is_multiple_of(2),
        "truth requires an even IMU rate for 2 Hz GNSS"
    );
    ensure!(
        config.duration_s > 0 && config.truth_hz > 0 && config.truth_hz.is_multiple_of(2),
        "invalid truth duration or mesh rate"
    );
    ensure!(
        config.truth_hz.is_multiple_of(u32::from(config.imu_hz)),
        "truth mesh must divide each physical IMU aperture exactly"
    );
    ensure!(
        config.jerk_density.is_finite() && config.jerk_density >= 0.0,
        "invalid truth angular-jerk intensity"
    );
    ensure!(
        initial_nav.iter().all(|v| v.is_finite())
            && config
                .specific_force_sensor_mps2
                .iter()
                .all(|v| v.is_finite()),
        "nonfinite truth state or force command"
    );
    let microcells = usize::try_from(config.truth_hz / u32::from(config.imu_hz)).unwrap();
    ensure!(
        microcells >= 2 && microcells.is_multiple_of(2),
        "each aperture requires an even number of fine cells for paired refinement"
    );
    let dt = 1.0 / f64::from(config.imu_hz);
    let h = 1.0 / f64::from(config.truth_hz);
    ensure!(
        config.gnss_phase_s.is_finite() && (0.0..=dt).contains(&config.gnss_phase_s),
        "GNSS phase is outside the physical aperture"
    );
    let offset_cells = (dt - config.gnss_phase_s) * f64::from(config.truth_hz);
    ensure!(
        (offset_cells - offset_cells.round()).abs() < 1e-9,
        "physical GNSS epoch must lie on the truth mesh"
    );
    let fix_cell = offset_cells.round() as usize;
    ensure!(
        fix_cell.is_multiple_of(2),
        "physical GNSS epoch must also lie on the paired coarse truth mesh"
    );
    let q = unit_quaternion(initial_nav[6..10].try_into().unwrap())?;
    let mount = unit_quaternion(initial_nav[16..20].try_into().unwrap())?;
    initial_nav[6..10].copy_from_slice(&q);
    initial_nav[16..20].copy_from_slice(&mount);
    let origin = initial_nav[0..3].try_into().unwrap();
    let mut fine = Body {
        displacement: [0.0; 3],
        velocity: initial_nav[3..6].try_into().unwrap(),
        q_es: q,
    };
    let mut coarse = fine;
    let mut motion = initial_motion;
    let mut refinement = TruthRefinement::new(config.truth_hz);
    let aperture_count = usize::from(config.duration_s) * usize::from(config.imu_hz);
    let mut apertures = Vec::with_capacity(aperture_count);
    let force = config.specific_force_sensor_mps2;
    for aperture in 0..aperture_count {
        let start_s = aperture as f64 / f64::from(config.imu_hz);
        let end_s = (aperture + 1) as f64 / f64::from(config.imu_hz);
        let has_fix = (aperture + 1).is_multiple_of(usize::from(config.imu_hz) / 2);
        let fix_epoch = end_s - config.gnss_phase_s;
        let mut gnss = if has_fix && fix_cell == 0 {
            let fine_fix = receiver_truth(&initial_nav, fine, motion, force, fix_epoch)?;
            let coarse_fix = receiver_truth(&initial_nav, coarse, motion, force, fix_epoch)?;
            refinement.observe_receiver(&fine_fix, &coarse_fix);
            Some(fine_fix)
        } else {
            None
        };
        let mut integral = [0.0; 3];
        let mut pair_integral = [0.0; 3];
        let mut pair_start = motion;
        for cell in 0..microcells {
            if cell.is_multiple_of(2) {
                pair_integral = [0.0; 3];
                pair_start = motion;
            }
            let (next, cell_integral) = sample_cell(motion, h, config.jerk_density, normal);
            fine = integrate_body(
                fine,
                origin,
                force,
                RateBridge::new(motion, next, cell_integral, h),
            )
            .with_context(|| {
                format!("fine truth integration at aperture {aperture}, cell {cell}")
            })?;
            integral = add(integral, cell_integral);
            pair_integral = add(pair_integral, cell_integral);
            motion = next;
            if (cell + 1).is_multiple_of(2) {
                // Aggregate the SAME physical increments; no new coarse draws.
                coarse = integrate_body(
                    coarse,
                    origin,
                    force,
                    RateBridge::new(pair_start, motion, pair_integral, 2.0 * h),
                )
                .with_context(|| {
                    format!("coarse truth integration at aperture {aperture}, cell {cell}")
                })?;
                refinement.observe(fine, coarse);
            }
            if has_fix && cell + 1 == fix_cell {
                let fine_fix = receiver_truth(&initial_nav, fine, motion, force, fix_epoch)?;
                let coarse_fix = receiver_truth(&initial_nav, coarse, motion, force, fix_epoch)?;
                refinement.observe_receiver(&fine_fix, &coarse_fix);
                gnss = Some(fine_fix);
            }
        }
        ensure!(
            !has_fix || gnss.is_some(),
            "physical receiver truth was not sampled"
        );
        apertures.push(MatchedApertureTruth {
            start_s,
            end_s,
            mean_specific_force: force,
            mean_rate: scale(integral, 1.0 / dt),
            end_nav: navigation_truth(&initial_nav, fine),
            end_rate: motion.rate,
            end_alpha: motion.alpha,
            gnss,
        });
    }
    Ok(MatchedTruth {
        config,
        motion_seed,
        initial_nav,
        initial_rate: initial_motion.rate,
        initial_alpha: initial_motion.alpha,
        apertures,
        refinement,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference() -> [f64; 23] {
        let mut state = [0.0; 23];
        state[0] = 6_378_137.0;
        state[6] = 1.0;
        state[16] = 1.0;
        state[20..23].copy_from_slice(&[0.002, 1.4, 1.5]);
        state
    }

    fn config(reference: [f64; 23]) -> MatchedTruthConfig {
        MatchedTruthConfig {
            imu_hz: 50,
            duration_s: 1,
            jerk_density: 0.003_162_277_660_168_379_4,
            gnss_phase_s: 0.005,
            truth_hz: 400,
            specific_force_sensor_mps2: supporting_specific_force(reference).unwrap(),
        }
    }

    fn near(a: [f64; 3], b: [f64; 3], tolerance: f64) {
        assert!(
            norm(sub(a, b)) <= tolerance,
            "{a:?} != {b:?}, tolerance {tolerance}"
        );
    }

    #[test]
    fn independent_kernel_factor_and_microcell_aggregation_recover_exact_aperture_law() {
        let h: f64 = 0.007;
        let density: f64 = 0.003;
        for cells in [1, 4] {
            let mut covariance = [[0.0; 3]; 3];
            for source in 0..3 * cells {
                let mut rate = 0.0;
                let mut alpha = 0.0;
                let mut integral = 0.0;
                for cell in 0..cells {
                    let z = std::array::from_fn(|i| if source == 3 * cell + i { 1.0 } else { 0.0 });
                    let noise = jerk_functionals(h, density, z);
                    integral += h * rate + 0.5 * h * h * alpha + noise[2];
                    rate += h * alpha + noise[1];
                    alpha += noise[0];
                }
                let effect = [alpha, rate, integral];
                for i in 0..3 {
                    for j in 0..3 {
                        covariance[i][j] += effect[i] * effect[j];
                    }
                }
            }
            let t = h * cells as f64;
            // Direct kernel Gram integrals in [alpha, omega, integral omega].
            let exact = [
                [t, t * t / 2.0, t.powi(3) / 6.0],
                [t * t / 2.0, t.powi(3) / 3.0, t.powi(4) / 8.0],
                [t.powi(3) / 6.0, t.powi(4) / 8.0, t.powi(5) / 20.0],
            ];
            for i in 0..3 {
                for j in 0..3 {
                    let expected = density * exact[i][j];
                    assert!((covariance[i][j] - expected).abs() <= expected.abs() * 2e-14);
                }
            }
        }
    }

    #[test]
    fn quartic_bridge_preserves_endpoints_derivatives_and_exact_integral() {
        let start = Motion {
            rate: [0.3, -0.2, 0.8],
            alpha: [0.7, -0.4, 0.2],
        };
        let h = 0.02;
        let (end, integral) = sample_cell(start, h, 0.03, &mut Normals::new(17));
        let bridge = RateBridge::new(start, end, integral, h);
        near(bridge.rate(0.0), start.rate, 1e-14);
        near(bridge.rate(1.0), end.rate, 1e-14);
        let endpoint_derivative = std::array::from_fn(|i| {
            start.alpha[i]
                + (2.0 * bridge.quadratic[i] + 3.0 * bridge.cubic[i] + 4.0 * bridge.quartic[i]) / h
        });
        near(endpoint_derivative, end.alpha, 2e-12);
        // Independent three-node Gauss quadrature is exact for this quartic.
        let node = (3.0_f64 / 5.0).sqrt();
        let mut quadrature = [0.0; 3];
        for (fraction, weight) in [
            ((1.0 - node) / 2.0, 5.0 / 18.0),
            (0.5, 4.0 / 9.0),
            ((1.0 + node) / 2.0, 5.0 / 18.0),
        ] {
            quadrature = add(quadrature, scale(bridge.rate(fraction), weight * h));
        }
        near(quadrature, integral, 1e-15);
    }

    #[test]
    fn independent_truth_prior_matches_existing_left_error_coordinates() {
        let mut reference = reference();
        reference[6..10].copy_from_slice(&rotation_exp([0.3, -0.2, 0.1]));
        reference[16..20].copy_from_slice(&rotation_exp([0.1, -0.05, 0.2]));
        let error = [
            0.2, -0.4, 0.6, 0.01, -0.03, 0.02, 0.01, -0.02, 0.03, 0.01, -0.02, 0.03, 0.0001,
            -0.0002, 0.0003, 0.025, 0.015, -0.01, 0.0001, 0.1, -0.2,
        ];
        let truth = inject_navigation_truth(reference, error).unwrap();
        let observed = crate::eval::consistency::state_error(&truth, &reference);
        for i in 0..21 {
            assert!(
                (observed[i] - error[i]).abs() < 1e-9,
                "coordinate {i}: {} vs {}",
                observed[i],
                error[i]
            );
        }
    }

    #[test]
    fn zero_jerk_gyro_means_and_earth_stationary_control_are_exact() {
        let reference = reference();
        let mut config = config(reference);
        config.jerk_density = 0.0;
        let initial_motion = Motion {
            rate: [0.4, -0.1, 0.2],
            alpha: [0.3, 0.2, -0.1],
        };
        let truth = generate_with_initial_motion(
            reference,
            5,
            config,
            initial_motion,
            &mut Normals::new(5),
        )
        .unwrap();
        for aperture in &truth.apertures {
            let middle = 0.5 * (aperture.start_s + aperture.end_s);
            near(
                aperture.mean_rate,
                add(initial_motion.rate, scale(initial_motion.alpha, middle)),
                5e-13,
            );
            near(
                aperture.end_rate,
                add(
                    initial_motion.rate,
                    scale(initial_motion.alpha, aperture.end_s),
                ),
                5e-13,
            );
            assert_eq!(
                aperture.mean_specific_force,
                config.specific_force_sensor_mps2
            );
            assert_eq!(aperture.end_alpha, initial_motion.alpha);
        }
        let stationary = generate_with_initial_motion(
            reference,
            5,
            config,
            Motion {
                rate: EARTH_RATE,
                alpha: [0.0; 3],
            },
            &mut Normals::new(5),
        )
        .unwrap();
        let end = stationary.apertures.last().unwrap();
        near(
            end.end_nav[0..3].try_into().unwrap(),
            reference[0..3].try_into().unwrap(),
            1e-10,
        );
        near(end.end_nav[3..6].try_into().unwrap(), [0.0; 3], 1e-11);
        near(end.mean_rate, EARTH_RATE, 1e-18);
        assert_eq!(
            stationary
                .apertures
                .iter()
                .filter(|a| a.gnss.is_some())
                .count(),
            2
        );
        assert_eq!(end.gnss.as_ref().unwrap().epoch_s, 0.995);
        near(
            end.gnss.as_ref().unwrap().point.velocity_ecef_mps,
            [0.0; 3],
            1e-11,
        );
    }

    #[test]
    fn receiver_velocity_and_acceleration_match_physical_time_derivatives() {
        let mut initial = reference();
        initial[6..10].copy_from_slice(&rotation_exp([0.2, -0.1, 0.3]));
        initial[16..20].copy_from_slice(&rotation_exp([0.11, 0.08, -0.05]));
        initial[3..6].copy_from_slice(&[7.0, -3.0, 1.0]);
        let body = Body {
            displacement: [0.0; 3],
            velocity: [7.0, -3.0, 1.0],
            q_es: initial[6..10].try_into().unwrap(),
        };
        let motion = Motion {
            rate: [0.4, -0.2, 0.3],
            alpha: [0.1, 0.07, -0.09],
        };
        let force = supporting_specific_force(initial).unwrap();
        let center = receiver_truth(&initial, body, motion, force, 0.0).unwrap();
        let delta = 0.001;
        let mut samples = Vec::new();
        for h in [-delta, delta] {
            let end = Motion {
                rate: add(motion.rate, scale(motion.alpha, h)),
                alpha: motion.alpha,
            };
            let integral = add(scale(motion.rate, h), scale(motion.alpha, h * h / 2.0));
            let body = integrate_body(
                body,
                initial[0..3].try_into().unwrap(),
                force,
                RateBridge::new(motion, end, integral, h),
            )
            .unwrap();
            samples.push(receiver_truth(&initial, body, end, force, h).unwrap());
        }
        let velocity = scale(
            sub(
                samples[1].point.position_ecef_m,
                samples[0].point.position_ecef_m,
            ),
            0.5 / delta,
        );
        let acceleration = scale(
            sub(
                samples[1].point.velocity_ecef_mps,
                samples[0].point.velocity_ecef_mps,
            ),
            0.5 / delta,
        );
        near(velocity, center.point.velocity_ecef_mps, 3e-6);
        near(acceleration, center.point.acceleration_ecef_mps2, 3e-6);
    }

    #[test]
    fn stochastic_truth_has_small_same_path_refinement_and_fixed_force() {
        let reference = reference();
        let mut config = config(reference);
        config.truth_hz = 4_000;
        config.gnss_phase_s = 0.0025;
        let truth = generate_matched_truth(reference, 1601, config).unwrap();
        assert_eq!(truth.refinement.compared_epochs, 2_000);
        assert_eq!(truth.refinement.compared_gnss_epochs, 2);
        assert!(
            truth.refinement.max_position_difference_m < 1e-5,
            "{:?}",
            truth.refinement
        );
        assert!(
            truth.refinement.max_velocity_difference_mps < 1e-5,
            "{:?}",
            truth.refinement
        );
        assert!(
            truth.refinement.max_rotation_difference_rad < 1e-6,
            "{:?}",
            truth.refinement
        );
        assert!(
            truth.refinement.max_gnss_velocity_difference_mps < 1e-5,
            "{:?}",
            truth.refinement
        );
        assert!(
            truth
                .apertures
                .iter()
                .all(|a| a.mean_specific_force == config.specific_force_sensor_mps2)
        );
        assert!(
            norm(sub(
                truth.initial_rate,
                truth.apertures.last().unwrap().end_rate
            )) > 0.01
        );
        assert!(truth.refinement.same_physical_endpoint_and_integral_draws);
        assert!(truth.refinement.shared_exact_aperture_means);
    }
}
