use super::*;
use crate::navigation::covariance::NumericalError;
use crate::navigation::geodetic::{Position, geodetic_to_ecef};
use crate::navigation::{MeasurementCovariance, SpectralDensity};
use stack_algebra::robotics::{
    rotation_vector_quaternion, triad_rotation, triad_rotation_direction,
};
use stack_algebra::{Factor, Matrix, Vector, vector};

#[test]
fn orthogonal_compression_preserves_dependent_and_tiny_sources() {
    // Many correlated coordinates driven by only seven physical sources,
    // including exact copies as occur when freezing a rebase baseline.
    let mut rows = Factor::<N, { C + 7 }>::zero();
    for (r, row) in rows.rows_mut().enumerate() {
        for k in 0..7 {
            row[N + k] = ((r * 3 + k * 5) % 11) as f32 * 0.003;
        }
    }
    *rows.row_mut(16) = *rows.row(23);
    *rows.row_mut(17) = *rows.row(0);
    *rows.row_mut(18) = *rows.row(1);
    *rows.row_mut(19) = *rows.row(2);
    let original = rows;
    rows.compress_columns_in_place().unwrap();
    for r in 0..N {
        for c in 0..N {
            let expected = (0..C + 7)
                .map(|k| f64::from(original[(r, k)]) * f64::from(original[(c, k)]))
                .sum::<f64>();
            let actual = (0..N)
                .map(|k| f64::from(rows[(r, k)]) * f64::from(rows[(c, k)]))
                .sum::<f64>();
            assert!((actual - expected).abs() <= 2e-6 * expected.abs());
        }
    }

    // The same dependent geometry remains valid when squared f32
    // amplitudes would underflow or overflow.
    for scale in [1e-28_f32, 1e-18, 1e18, 1e28] {
        let mut scaled = Factor::<N, { C + 7 }>::from_fn(|r, c| original[(r, c)] * scale);
        let source = scaled;
        scaled.compress_columns_in_place().unwrap();
        for r in 0..N {
            for c in 0..N {
                let expected = (0..C + 7)
                    .map(|k| f64::from(source[(r, k)]) * f64::from(source[(c, k)]))
                    .sum::<f64>();
                let actual = (0..N)
                    .map(|k| f64::from(scaled[(r, k)]) * f64::from(scaled[(c, k)]))
                    .sum::<f64>();
                assert!((actual - expected).abs() <= 2e-6 * expected.abs());
            }
        }
    }

    // A genuinely independent amplitude whose square underflows in f32
    // is still represented, rather than mistaken for a fixed direction.
    let mut tiny = Factor::<N, { N + 7 }>::zero();
    for (r, row) in tiny.rows_mut().enumerate().take(N - 1) {
        row[r] = 0.01;
    }
    tiny[(N - 1, N + 6)] = 2e-25;
    let reduced = tiny.compress_in_place().unwrap();
    assert_eq!(reduced[(N - 1, N - 1)], 2e-25);
    assert_eq!(reduced[(N - 1, N - 1)] * reduced[(N - 1, N - 1)], 0.);

    // A finite input can overflow in an already completed factor column;
    // later pivot norms alone cannot detect this unsupported magnitude.
    let mut overflow = Factor::<N, { N + 7 }>::zero();
    overflow[(0, 0)] = 1.;
    overflow[(0, 1)] = 1.;
    overflow[(1, 0)] = f32::MAX;
    overflow[(1, 1)] = f32::MAX;
    assert_eq!(overflow.compress_in_place(), Err(NumericalError::NonFinite));
}

struct StraightMotion {
    position: Position<Ecef>,
    q_en: Rotation<Ecef, Ned>,
    q_es: Rotation<Ecef, Sensor>,
    q_cs: Rotation<Car, Sensor>,
    acceleration: Vector3<Ecef>,
    correction: Vector3<Sensor>,
}
impl StraightMotion {
    fn new() -> Self {
        let position = geodetic_to_ecef(0.7, -1.4, 100.).unwrap();
        let q_en = ned_to_ecef(0.7, -1.4).unwrap();
        let q_nc =
            Rotation::<Ned, Car>::from_rotation_vector(Vector3::new(0., 0., -2.3)).unwrap();
        let q_cs = Rotation::<Car, Sensor>::from_quaternion(
            rotation_vector_quaternion(&vector![0.; 0.; 1.5])
                * (rotation_vector_quaternion(&vector![0.; 0.04; 0.])
                    * rotation_vector_quaternion(&vector![3.11; 0.; 0.])),
        )
        .unwrap();
        let q_ec = q_en * q_nc;
        Self {
            position,
            q_en,
            q_es: q_ec * q_cs,
            q_cs,
            acceleration: q_ec * Vector3::new(2., 0., 0.),
            correction: Vector3::new(0.001, -0.011, 0.005),
        }
    }
    fn quiet(&self) -> ImuInput {
        let (g, _) = gravity(self.position);
        ImuInput {
            specific_force: self.q_es.inverse() * -g,
            angular_rate: self.q_es.inverse() * EARTH_RATE - self.correction,
        }
    }
    fn input(&self, time: f32) -> ImuInput {
        let v = self.acceleration * time;
        let displacement = self.acceleration * 0.5 * time * time;
        let position = self.position + displacement.cast::<f64>();
        let (g, _) = gravity(position);
        ImuInput {
            specific_force: self.q_es.inverse()
                * (self.acceleration - g + EARTH_RATE.cross(&v) * 2.),
            angular_rate: self.quiet().angular_rate,
        }
    }
    fn receiver(&self, time: f32) -> GnssObservation {
        GnssObservation {
            stamp_s: 10. + f64::from(time),
            position_e: self.position
                + Vector3::from_vector(
                    (self.acceleration * 0.5 * time * time)
                        .into_vector()
                        .cast::<f64>(),
                ),
            velocity_e: self.acceleration * time,
            velocity_projection: VelocityProjection::Ecef,
            covariance: MeasurementCovariance::diagonal(
                vector![1.; 1.; 1.; 0.0004; 0.0004; 0.0004],
            )
            .unwrap(),
        }
    }
    fn alignment(&self, config: &Config) -> MotionAlignment {
        let quiet = self.quiet();
        MotionAlignment::new(
            self.receiver(0.),
            quiet.specific_force,
            quiet.angular_rate,
            1.,
            config,
        )
        .unwrap()
    }
}
fn integrate(motion: &StraightMotion, alignment: &mut MotionAlignment, end: f64, config: &Config) {
    while alignment.epoch_s() < end {
        let start_s = alignment.epoch_s();
        let end_s = (start_s + 0.01).min(end);
        alignment
            .propagate(
                ImuInterval {
                    start_s,
                    end_s,
                    input: motion.input(((start_s + end_s) * 0.5 - 10.) as f32),
                },
                (end_s - start_s) as f32,
                config,
            )
            .unwrap();
    }
}

#[test]
fn propagated_sources_match_dense_covariance_with_shared_apertures() {
    let motion = StraightMotion::new();
    let mut config = Config::default();
    config.filter.noise.imu = SpectralDensity::correlated(Matrix::from_fn(|r, c| {
        1e-7 * (r + 1) as f32 * (c + 1) as f32 + if r == c { 1e-5 } else { 0. }
    }))
    .unwrap();
    for reuse in [false, true] {
        let mut a = motion.alignment(&config);
        a.relative =
            Rotation::from_rotation_vector(Vector3::<Sensor>::new(0.2, -0.3, 0.4)).unwrap();
        for r in 0..N {
            for c in 0..C {
                a.factor[r][c] = (((r * 7 + c * 11) % 17) as f32 - 8.) * 0.001;
            }
            a.factor[r][r] += 0.03;
        }
        let old = a.factor;
        let input = ImuInput {
            specific_force: Vector3::new(0.5, -0.3, -9.7),
            angular_rate: Vector3::new(0.13, -0.09, 0.2),
        };
        let interval = ImuInterval {
            start_s: a.epoch_s(),
            end_s: a.epoch_s() + 0.006,
            input,
        };
        let dt = (interval.end_s - interval.start_s) as f32;
        let angle = (input.angular_rate + a.gyro_correction) * dt;
        let r0 = a.relative.matrix();
        let r1 = (a.relative
            * Rotation::<Sensor, Sensor>::from_rotation_vector(angle).unwrap())
        .matrix();
        let gamma = (r0 * left_jacobian(angle.as_vector())) * dt;
        let force1 = r1 * input.specific_force.as_vector();
        let va = skew(&(r0 * input.specific_force.as_vector() + force1)) * (-0.5 * dt);
        let vf = (r0 + r1) * (0.5 * dt);
        let vg = (skew(&force1) * gamma) * (-0.5 * dt);
        // Dense f64 source propagation is independent of the sparse update
        // and orthogonal compression. Include every frozen/current cross term.
        let mut f = [[0.0_f64; N]; N];
        let mut g = [[0.0_f64; 6]; N];
        for (r, row) in f.iter_mut().enumerate() {
            row[r] = 1.;
        }
        for r in 0..3 {
            for c in 0..3 {
                f[r][9 + c] = f64::from(gamma[(r, c)]);
                f[3 + r][c] = f64::from(va[(r, c)]);
                f[3 + r][6 + c] = f64::from(vf[(r, c)]);
                f[3 + r][9 + c] = f64::from(vg[(r, c)]);
                g[r][3 + c] = f64::from(gamma[(r, c)]);
                g[3 + r][c] = f64::from(vf[(r, c)]);
                g[3 + r][3 + c] = f64::from(vg[(r, c)]);
            }
        }
        let latent = config.filter.noise.bias_clock.factor();
        let white = config.filter.noise.imu.factor();
        let mut expected = [[0.0_f64; C + 7 + 6]; N];
        for r in 0..N {
            for c in 0..C {
                expected[r][c] = (0..N).map(|j| f[r][j] * f64::from(old[j][c])).sum();
            }
            for c in 0..7 {
                expected[r][C + c] = f64::from(dt).sqrt()
                    * [6, 7, 8, 9, 10, 11, 15]
                        .into_iter()
                        .enumerate()
                        .map(|(j, k)| {
                            0.5 * (f[r][k] + if r == k { 1. } else { 0. })
                                * f64::from(latent[(j, c)])
                        })
                        .sum::<f64>();
            }
            for c in 0..6 {
                let column = if reuse { N + c } else { C + 7 + c };
                expected[r][column] += (0..6)
                    .map(|j| g[r][j] * f64::from(white[(j, c)]))
                    .sum::<f64>()
                    / 0.01_f64.sqrt();
            }
        }
        a.advance(interval, 0.01, reuse, &config).unwrap();
        for r in 0..N {
            for c in 0..N {
                let wanted = (0..C + 7 + 6)
                    .map(|k| expected[r][k] * expected[c][k])
                    .sum::<f64>();
                let actual = (0..C)
                    .map(|k| f64::from(a.factor[r][k]) * f64::from(a.factor[c][k]))
                    .sum::<f64>();
                let bound = (expected[r].iter().map(|x| x * x).sum::<f64>()
                    * expected[c].iter().map(|x| x * x).sum::<f64>())
                .sqrt();
                assert!(
                    (actual - wanted).abs() < 3e-6 * bound,
                    "reuse={reuse}, ({r},{c})"
                );
            }
        }
    }
}

#[test]
fn remainder_with_correlated_driving_noise_matches_dense_covariance() {
    use crate::navigation::prediction::{continuous_transition, latent_injection};
    let motion = StraightMotion::new();
    let mut config = Config::default();
    config.filter.noise.imu = SpectralDensity::diagonal(Vector::zeros()).unwrap();
    config.filter.noise.bias_clock = SpectralDensity::correlated(Matrix::from_fn(|r, c| {
        1e-9 * (r + 1) as f32 * (c + 1) as f32 + if r == c { 1e-8 } else { 0. }
    }))
    .unwrap();
    let mut a = motion.alignment(&config);
    integrate(&motion, &mut a, 12., &config);
    let last = motion.receiver(2.);
    let (state, initial) = a.finish(last, 0.35, 12., &config).unwrap().unwrap();
    let (actual_state, actual) = a.finish(last, 0.35, 12.005, &config).unwrap().unwrap();
    let duration = (12.005_f64 - 12.) as f32;
    let prediction = Prediction::new(&state, a.last_input, duration).unwrap();
    assert_eq!(actual_state.to_array(), prediction.end.to_array());
    let dynamics =
        continuous_transition(&prediction.state_at(0.5 * duration).unwrap(), a.last_input);
    let injection = latent_injection();
    let driving = config.filter.noise.bias_clock.factor();
    let mut sources = [[0.0_f64; 7]; 21];
    for r in 0..21 {
        for c in 0..7 {
            sources[r][c] = f64::from(duration).sqrt()
                * (0..7)
                    .map(|j| {
                        let transported = f64::from(injection[(r, j)])
                            + 0.5
                                * f64::from(duration)
                                * (0..21)
                                    .map(|k| {
                                        f64::from(dynamics[(r, k)])
                                            * f64::from(injection[(k, j)])
                                    })
                                    .sum::<f64>();
                        transported * f64::from(driving[(j, c)])
                    })
                    .sum::<f64>();
        }
    }
    let p = initial.to_covariance();
    let got = actual.to_covariance();
    let full_transition = prediction.transition();
    let mut left = [[0.0_f64; 21]; 21];
    for r in 0..21 {
        for c in 0..21 {
            left[r][c] = (0..21)
                .map(|k| f64::from(full_transition[(r, k)]) * f64::from(p[(k, c)]))
                .sum();
        }
    }
    let expected: [[f64; 21]; 21] = core::array::from_fn(|r| {
        core::array::from_fn(|c| {
            (0..21)
                .map(|k| left[r][k] * f64::from(full_transition[(c, k)]))
                .sum::<f64>()
                + (0..7).map(|k| sources[r][k] * sources[c][k]).sum::<f64>()
        })
    });
    for r in 0..21 {
        for c in 0..21 {
            let scale = (expected[r][r] * expected[c][c]).sqrt();
            assert!(
                (f64::from(got[(r, c)]) - expected[r][c]).abs() <= 5e-6 * scale,
                "remainder covariance ({r}, {c})"
            );
        }
    }
}

#[test]
fn upside_down_unknown_yaw_starts_from_gravity_and_acceleration() {
    let motion = StraightMotion::new();
    let config = Config::default();
    let mut alignment = motion.alignment(&config);
    integrate(&motion, &mut alignment, 12., &config);
    let (state, prior) = alignment
        .finish(motion.receiver(2.), 0.35, 12., &config)
        .unwrap()
        .unwrap();
    let error = state.q_cs.matrix() * motion.q_cs.matrix().T();
    for r in 0..3 {
        for k in 0..3 {
            assert!(
                (error[(r, k)] - if r == k { 1. } else { 0. }).abs() < 0.001,
                "{error:?}"
            );
        }
    }
    for r in 0..3 {
        assert!((state.b_omega[r] - motion.correction[r]).abs() < 1e-6);
        assert_eq!(state.b_f[r], 0.);
    }
    assert!(prior.variances().iter().all(|v| v.is_finite() && *v >= 0.));
}

#[test]
fn end_velocity_noise_is_shared_by_yaw_velocity_and_mounting() {
    let motion = StraightMotion::new();
    let config = Config::default();
    let mut alignment = motion.alignment(&config);
    integrate(&motion, &mut alignment, 12., &config);
    let (state, prior) = alignment
        .finish(motion.receiver(2.), 0.35, 12., &config)
        .unwrap()
        .unwrap();
    let covariance = prior.to_covariance();
    let down = motion.q_en * Vector3::new(0., 0., 1.);
    let lateral = state.car_attitude() * Vector3::new(0., 1., 0.);
    let sensor_yaw_velocity = (0..3)
        .map(|r| {
            (0..3)
                .map(|k| down[r] * covariance[(6 + r, 3 + k)] * lateral[k])
                .sum::<f32>()
        })
        .sum::<f32>();
    let mount_yaw_velocity = (0..3)
        .map(|k| covariance[(17, 3 + k)] * lateral[k])
        .sum::<f32>();
    // dpsi/dv_perpendicular = 1/|Delta v|, sharing the final v likelihood.
    assert!(
        (sensor_yaw_velocity - 0.0004 / 4.).abs() < 2e-6,
        "{sensor_yaw_velocity}"
    );
    // The same final-velocity angular error enters sensor yaw and course;
    // their difference cancels in mounting yaw for this straight motion.
    assert!(mount_yaw_velocity.abs() < 2e-6, "{mount_yaw_velocity}");
}

#[test]
fn no_acceleration_does_not_invent_a_heading() {
    let motion = StraightMotion::new();
    let config = Config::default();
    let mut alignment = motion.alignment(&config);
    for _ in 0..200 {
        let start_s = alignment.epoch_s();
        alignment
            .propagate(
                ImuInterval {
                    start_s,
                    end_s: start_s + 0.01,
                    input: motion.quiet(),
                },
                0.010001,
                &config,
            )
            .unwrap();
    }
    let mut last = motion.receiver(0.);
    last.stamp_s = alignment.epoch_s();
    assert!(
        alignment
            .finish(last, 0.35, alignment.epoch_s(), &config)
            .unwrap()
            .is_none()
    );
}

#[test]
fn manual_mount_is_preserved_without_a_stationary_heading() {
    let motion = StraightMotion::new();
    let mut config = Config::default();
    config.initialization.mount_mode = MountMode::Manual(motion.q_cs);
    let mut alignment = motion.alignment(&config);
    integrate(&motion, &mut alignment, 12., &config);
    let (state, covariance) = alignment
        .finish(motion.receiver(2.), 0.35, 12., &config)
        .unwrap()
        .unwrap();
    assert_eq!(state.q_cs.quaternion(), motion.q_cs.quaternion());
    let variance = covariance.variances();
    for r in 0..3 {
        assert!(
            (variance[15 + r]
                - config.initialization.prior_std[15 + r]
                    * config.initialization.prior_std[15 + r])
                .abs()
                < 1e-7
        );
    }
}

#[test]
fn partial_boundary_and_remainder_share_the_same_gyro_mean() {
    let motion = StraightMotion::new();
    let mut config = Config::default();
    config.initialization.prior_std = Vector::zeros();
    config.initialization.gravity_residual_std_mps2 = 0.;
    config.filter.noise.imu =
        crate::navigation::SpectralDensity::diagonal(vector![0.; 0.; 0.; 0.01; 0.; 0.])
            .unwrap();
    config.filter.noise.bias_clock =
        crate::navigation::SpectralDensity::diagonal(Vector::zeros()).unwrap();
    let mut alignment = motion.alignment(&config);
    integrate(&motion, &mut alignment, 12., &config);
    alignment.factor = Factor::zero();
    alignment.first.covariance = MeasurementCovariance::diagonal(Vector::zeros()).unwrap();
    let boundary = ImuInterval {
        start_s: 12.,
        end_s: 12.005,
        input: motion.input(2.005),
    };
    alignment.propagate(boundary, 0.01, &config).unwrap();
    let mut receiver = motion.receiver(2.005);
    receiver.stamp_s = boundary.end_s;
    receiver.covariance = MeasurementCovariance::diagonal(Vector::zeros()).unwrap();
    let (_, covariance) = alignment.finish(receiver, 0.35, 12.01, &config).unwrap().unwrap();
    let sensor_axis = motion.q_es * Vector3::new(1., 0., 0.);
    let (g, _) = gravity(motion.position);
    let up = (-g).normalized().unwrap();
    let horizontal_axis = sensor_axis - up * up.dot(&sensor_axis);
    let h = horizontal_axis.normalized().unwrap();
    let mut map = Matrix::<1, 21>::zeros();
    map.block_mut_at::<1, 3, 0, 6>()
        .copy_from(&h.as_vector().T());
    let actual = *covariance.projected_variances(&map).unwrap().at::<0, 0>();
    // Q/T * (h1+h2)^2, not Q/T*(h1^2+h2^2).
    let expected = 0.01 * 0.01 * horizontal_axis.dot(&horizontal_axis);
    assert!((actual - expected).abs() < 2e-7, "{actual} != {expected}");
    assert!(actual > 1.9 * expected * 0.5);
}

#[test]
fn future_driving_noise_does_not_change_earlier_gravity_or_clock() {
    let motion = StraightMotion::new();
    let mut config = Config::default();
    config.filter.noise.bias_clock = crate::navigation::SpectralDensity::diagonal(vector![
        0.1; 0.2; 0.3; 0.0001; 0.0002; 0.0003; 0.05
    ])
    .unwrap();
    let mut alignment = motion.alignment(&config);
    let mut initial_factor = alignment.factor;
    let initial = Udu::from_full_factor_in_place(&mut initial_factor)
        .unwrap()
        .to_covariance();
    integrate(&motion, &mut alignment, 12., &config);
    let mut final_factor = alignment.factor;
    let final_covariance = Udu::from_full_factor_in_place(&mut final_factor)
        .unwrap()
        .to_covariance();
    for r in 0..3 {
        assert!((final_covariance[(12 + r, 12 + r)] - initial[(12 + r, 12 + r)]).abs() < 2e-6);
        assert!((final_covariance[(6 + r, 12 + r)] - initial[(6 + r, 12 + r)]).abs() < 2e-6);
        assert!(final_covariance[(6 + r, 6 + r)] > initial[(6 + r, 6 + r)] + 0.19);
    }
    assert!((final_covariance[(16, 16)] - initial[(16, 16)]).abs() < 1e-7);
    assert!((final_covariance[(15, 16)] - initial[(15, 16)]).abs() < 1e-7);
    assert!(final_covariance[(15, 15)] > 0.099);
}

#[test]
fn rebase_keeps_boundary_noise_and_its_baseline_correlation() {
    let truth = StraightMotion::new();
    let mut config = Config::default();
    config.initialization.prior_std = Vector::zeros();
    config.initialization.gravity_residual_std_mps2 = 0.;
    config.filter.noise.imu =
        crate::navigation::SpectralDensity::diagonal(vector![0.; 0.; 0.; 0.01; 0.; 0.])
            .unwrap();
    config.filter.noise.bias_clock =
        crate::navigation::SpectralDensity::diagonal(Vector::zeros()).unwrap();
    let mut alignment = truth.alignment(&config);
    integrate(&truth, &mut alignment, 12., &config);
    alignment.factor = Factor::zero();
    alignment
        .propagate(
            ImuInterval {
                start_s: 12.,
                end_s: 12.005,
                input: truth.input(2.005),
            },
            0.01,
            &config,
        )
        .unwrap();
    let original_force = alignment.quiet_force;
    let mut first = truth.receiver(2.005);
    first.stamp_s = 12.005;
    alignment.rebase(first, 12.01, &config).unwrap();
    assert_eq!(alignment.start_s(), 12.005);
    assert_eq!(alignment.epoch_s(), 12.01);
    assert_eq!(alignment.origin_s, 10.);
    assert_eq!(alignment.quiet_force, original_force);
    let mut factor = alignment.factor;
    let p = Udu::from_full_factor_in_place(&mut factor)
        .unwrap()
        .to_covariance();
    assert!((p[(0, 0)] - 0.0001).abs() < 1e-8);
    assert!((p[(17, 17)] - 0.000025).abs() < 1e-8);
    assert!((p[(0, 17)] - 0.00005).abs() < 1e-8);
    assert!((p[(20, 20)] - 1.).abs() < 1e-6);
    assert!((p[(0, 20)] - 0.01).abs() < 1e-7);
}

#[test]
fn rebase_retains_original_gravity_position_uncertainty() {
    let truth = StraightMotion::new();
    let mut config = Config::default();
    config.initialization.prior_std = Vector::zeros();
    config.initialization.gravity_residual_std_mps2 = 0.;
    config.filter.noise.imu =
        crate::navigation::SpectralDensity::diagonal(Vector::zeros()).unwrap();
    config.filter.noise.bias_clock =
        crate::navigation::SpectralDensity::diagonal(Vector::zeros()).unwrap();
    let mut alignment = truth.alignment(&config);
    alignment.origin.covariance =
        MeasurementCovariance::diagonal(vector![1e6; 1e6; 1e6; 0.; 0.; 0.]).unwrap();
    alignment.first.covariance = alignment.origin.covariance;
    integrate(&truth, &mut alignment, 11., &config);
    let mut first = truth.receiver(1.);
    first.covariance = MeasurementCovariance::diagonal(Vector::zeros()).unwrap();
    alignment.rebase(first, 11., &config).unwrap();
    integrate(&truth, &mut alignment, 12., &config);
    let mut last = truth.receiver(2.);
    last.covariance = MeasurementCovariance::diagonal(Vector::zeros()).unwrap();
    let (_, prior) = alignment.finish(last, 0.35, 12., &config).unwrap().unwrap();
    let variance = prior.variances();
    assert!(variance.as_slice()[6..9].iter().sum::<f32>() > 1e-9);
    assert!(variance.as_slice()[..6].iter().all(|v| *v == 0.));
    alignment.origin.covariance = MeasurementCovariance::diagonal(Vector::zeros()).unwrap();
    let (_, exact) = alignment.finish(last, 0.35, 12., &config).unwrap().unwrap();
    assert!(exact.variances().iter().all(|v| *v == 0.));
}

#[test]
fn full_angle_alignment_matches_independent_symbolic_references() {
    let csv = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tools/navigation_validation/motion_alignment_reference.csv"
    ));
    let mut input = [0.; 12];
    let mut expected_rotation = [[0.; 3]; 3];
    let mut cases = 0;
    for line in csv.lines().skip(1) {
        let mut fields = line.split(',');
        let case = fields.next().unwrap();
        let quantity = fields.next().unwrap();
        let rows: usize = fields.next().unwrap().parse().unwrap();
        let columns: usize = fields.next().unwrap().parse().unwrap();
        match quantity {
            "input" => {
                assert_eq!((rows, columns), (1, 12));
                for x in &mut input {
                    *x = fields.next().unwrap().parse().unwrap();
                }
            }
            "rotation" => {
                assert_eq!((rows, columns), (3, 3));
                for x in expected_rotation.iter_mut().flatten() {
                    *x = fields.next().unwrap().parse().unwrap();
                }
            }
            "jacobian" => {
                assert_eq!((rows, columns), (3, 12));
                let mut expected = [[0.; 12]; 3];
                for x in expected.iter_mut().flatten() {
                    *x = fields.next().unwrap().parse::<f32>().unwrap();
                }
                let values: [Vector<3>; 4] =
                    core::array::from_fn(|r| Vector::from_fn(|k, _| input[3 * r + k]));
                let rotation =
                    triad_rotation(&values[0], &values[1], &values[2], &values[3]).unwrap();
                for r in 0..3 {
                    for k in 0..3 {
                        assert!(
                            (rotation[(r, k)] - expected_rotation[r][k]).abs() < 5e-6,
                            "case {case}, R[{r},{k}]"
                        );
                    }
                }
                for column in 0..12 {
                    let mut direction = [Vector::<3>::zeros(); 4];
                    direction[column / 3][column % 3] = 1.;
                    let actual = triad_rotation_direction(
                        &values[0],
                        &values[1],
                        &values[2],
                        &values[3],
                        &direction[0],
                        &direction[1],
                        &direction[2],
                        &direction[3],
                    )
                    .unwrap();
                    for r in 0..3 {
                        assert!(
                            (actual[r] - expected[r][column]).abs()
                                <= 5e-5 * (1. + expected[r][column].abs()),
                            "case {case}, H[{r},{column}]: {} != {}",
                            actual[r],
                            expected[r][column]
                        );
                    }
                }
                cases += 1;
            }
            _ => panic!("unknown quantity {quantity}"),
        }
        assert!(fields.next().is_none());
    }
    assert_eq!(cases, 8);
}

#[test]
fn turning_start_resolves_nonzero_antenna_and_rear_axle_geometry() {
    let truth = StraightMotion::new();
    let mut config = Config::default();
    config.initialization.antenna_height_m = 1.7;
    config.initialization.rear_axle_distance_m = 2.2;
    config.filter.geometry.antenna_fixed_car = Vector3::new(0.6, 0.2, 0.);
    let antenna = Vector3::<Car>::new(0.6, 0.2, -1.7);
    let rear = Vector3::<Car>::new(-2.2, 0., 0.);
    // The rear point accelerates forward while yaw and roll rates change.
    // Roll is zero at both endpoints but its final rate is nonzero, so
    // antenna height contributes a real transverse antenna velocity.
    let kinematics = |t: f32| {
        let roll = 0.012 * t * t * (2. - t);
        let roll_rate = 0.012 * (4. * t - 3. * t * t);
        let roll_acceleration = 0.012 * (4. - 6. * t);
        let yaw_rate = 0.12 * t;
        let q_nc = Rotation::<Ned, Car>::from_quaternion(
            rotation_vector_quaternion(&vector![0.; 0.; -2.3 + 0.06 * t * t])
                * rotation_vector_quaternion(&vector![roll; 0.; 0.]),
        )
        .unwrap();
        let q_ec = truth.q_en * q_nc;
        let q_es = q_ec * truth.q_cs;
        let rate_c =
            Vector3::<Car>::new(roll_rate, yaw_rate * roll.sin(), yaw_rate * roll.cos());
        let rate_derivative = Vector3::<Car>::new(
            roll_acceleration,
            0.12 * roll.sin() + yaw_rate * roll.cos() * roll_rate,
            0.12 * roll.cos() - yaw_rate * roll.sin() * roll_rate,
        );
        let velocity_c = Vector3::new(2. * t, 0., 0.) - rate_c.cross(&rear);
        let acceleration_c =
            Vector3::new(2., 0., 0.) - rate_derivative.cross(&rear) + rate_c.cross(&velocity_c);
        (
            q_ec,
            q_es,
            q_ec * velocity_c,
            q_ec * acceleration_c,
            q_ec * rate_c,
        )
    };
    let (q_ec0, _, _, _, _) = kinematics(0.);
    let mut first = truth.receiver(0.);
    let initial_lever = q_ec0 * antenna;
    first.position_e += initial_lever.cast::<f64>();
    let quiet = truth.quiet();
    let mut alignment =
        MotionAlignment::new(first, quiet.specific_force, quiet.angular_rate, 1., &config)
            .unwrap();
    let mut position = truth.position;
    let mut rebased: Option<MotionAlignment> = None;
    for step in 0..200 {
        let t0 = step as f32 * 0.01;
        let t1 = (step + 1) as f32 * 0.01;
        let (_, _, v0, _, _) = kinematics(t0);
        let (_, _, v1, _, _) = kinematics(t1);
        let (_, q_es, velocity, acceleration, rate) = kinematics(0.5 * (t0 + t1));
        let (g, _) = gravity(position);
        let input = ImuInput {
            specific_force: q_es.inverse()
                * (acceleration - g + EARTH_RATE.cross(&velocity) * 2.),
            angular_rate: q_es.inverse() * (rate + EARTH_RATE) - truth.correction,
        };
        let start_s = alignment.epoch_s();
        let end_s = if step == 199 { 12. } else { start_s + 0.01 };
        if let Some(other) = rebased.as_mut() {
            other
                .propagate(
                    ImuInterval {
                        start_s,
                        end_s,
                        input,
                    },
                    0.010001,
                    &config,
                )
                .unwrap();
        }
        alignment
            .propagate(
                ImuInterval {
                    start_s,
                    end_s,
                    input,
                },
                0.010001,
                &config,
            )
            .unwrap();
        position += ((v0 + v1) * 0.005).cast::<f64>();
        if step == 99 {
            let (q_ec, _, velocity, _, rate) = kinematics(t1);
            let lever = q_ec * antenna;
            let mut fix = truth.receiver(t1);
            fix.stamp_s = end_s;
            fix.position_e = position + lever.cast::<f64>();
            fix.velocity_e = velocity + rate.cross(&lever);
            let mut other = alignment.clone();
            other.rebase(fix, end_s, &config).unwrap();
            rebased = Some(other);
        }
    }
    let (q_ec, q_es, velocity, _, rate) = kinematics(2.);
    let lever = q_ec * antenna;
    let mut last = truth.receiver(2.);
    last.position_e = position + lever.cast::<f64>();
    last.velocity_e = velocity + rate.cross(&lever);
    for alignment in [&alignment, rebased.as_ref().unwrap()] {
        let (state, covariance) = alignment.finish(last, 0.35, 12., &config).unwrap().unwrap();
        let attitude_error = state.q_es.matrix() * q_es.matrix().T();
        let mount_error = state.q_cs.matrix() * truth.q_cs.matrix().T();
        for r in 0..3 {
            for k in 0..3 {
                assert!(
                    (attitude_error[(r, k)] - if r == k { 1. } else { 0. }).abs() < 0.0015,
                    "{attitude_error:?}"
                );
                assert!(
                    (mount_error[(r, k)] - if r == k { 1. } else { 0. }).abs() < 0.0015,
                    "{mount_error:?}"
                );
            }
        }
        for r in 0..3 {
            assert!((state.x_e[r] - position[r]).abs() < 0.004);
            assert!((state.v_e[r] - velocity[r]).abs() < 0.003);
        }
        let p = covariance.to_covariance();
        assert!((6..9).any(|row| p[(row, 19)].abs() > 1e-5));
        assert!((15..18).any(|row| p[(row, 20)].abs() > 1e-5));
    }
}
