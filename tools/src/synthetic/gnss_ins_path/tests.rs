use super::*;

fn stationary(duration_s: f64) -> MotionProfile {
    MotionProfile::from_dsl_str(&format!(
        "initial lat=45 lon=-75 alt=100 speed=0 yaw=0 pitch=0 roll=0\nwait {duration_s}s"
    ))
    .unwrap()
}

fn relative_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual / expected - 1.0).abs() <= tolerance,
        "actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

#[test]
fn oversampling_preserves_aperture_times_and_first_stationary_mean() {
    let profile = stationary(2.0);
    let baseline = generate(&profile, PathGenConfig::default()).unwrap();
    for sim_osr in [1, 2, 5, 16] {
        let path = generate(
            &profile,
            PathGenConfig {
                sim_osr,
                ..PathGenConfig::default()
            },
        )
        .unwrap();
        assert_eq!(path.imu.len(), 200);
        assert_eq!(path.imu.len(), path.truth.len());
        assert_eq!(path.imu.len(), path.end_truth.len());
        for (i, ((imu, start), end)) in path
            .imu
            .iter()
            .zip(&path.truth)
            .zip(&path.end_truth)
            .enumerate()
        {
            assert!((imu.t_s - i as f64 / 100.0).abs() < 1e-12);
            assert_eq!(imu.t_s, start.t_s);
            assert!((end.t_s - (i + 1) as f64 / 100.0).abs() < 1e-12);
            for axis in 0..3 {
                assert!(
                    (imu.accel_car_mps2[axis] - baseline.imu[i].accel_car_mps2[axis]).abs() < 1e-12
                );
                assert!(
                    (imu.gyro_car_radps[axis] - baseline.imu[i].gyro_car_radps[axis]).abs() < 1e-15
                );
            }
        }
        assert_eq!(
            path.gnss.iter().map(|s| s.t_s).collect::<Vec<_>>(),
            [0.0, 0.5, 1.0, 1.5]
        );
        assert_eq!(path.end_truth.last().unwrap().t_s, 2.0);
    }
}

#[test]
fn visibility_controls_gnss_without_creating_an_imu_gap() {
    let profile = MotionProfile::from_dsl_str(
        "initial lat=45 lon=-75 alt=100 speed=0 yaw=0 pitch=0 roll=0
         wait 1s gps=on
         wait 1s gps=off
         wait 1s gps=on",
    )
    .unwrap();
    let path = generate(
        &profile,
        PathGenConfig {
            sim_osr: 4,
            ..PathGenConfig::default()
        },
    )
    .unwrap();
    assert_eq!(path.imu.len(), 300);
    assert_eq!(path.end_truth.last().unwrap().t_s, 3.0);
    assert_eq!(
        path.gnss.iter().map(|s| s.t_s).collect::<Vec<_>>(),
        [0.0, 0.5, 2.0, 2.5]
    );
}

#[test]
fn final_truth_contains_the_moved_endpoint_instead_of_reusing_the_start() {
    let profile = MotionProfile::from_dsl_str(
        "initial lat=0 lon=0 alt=0 vx=10 vy=0 vz=0 yaw=0 pitch=0 roll=0\nwait 1s",
    )
    .unwrap();
    for sim_osr in [1, 8] {
        let path = generate(
            &profile,
            PathGenConfig {
                sim_osr,
                ..PathGenConfig::default()
            },
        )
        .unwrap();
        let endpoint = path.end_truth.last().unwrap();
        assert_eq!(endpoint.t_s, 1.0);
        assert!(endpoint.lat_deg > path.truth.last().unwrap().lat_deg);
        let north_distance = endpoint.lat_deg.to_radians() * geo_param([0.0; 3]).rm;
        assert!((north_distance - 10.0).abs() < 1e-6);
    }
}

#[test]
fn bias_truth_retains_start_mean_end_and_matches_added_measurement_bias() {
    let mut noise = MeasurementNoiseConfig::zero();
    noise.imu.gyro.bias = [0.1, -0.2, 0.3];
    noise.imu.accel.bias = [0.2, -0.3, 0.4];
    noise.imu.gyro.bias_process = BiasProcess::RandomWalk { density: [0.01; 3] };
    noise.imu.accel.bias_process = BiasProcess::RandomWalk { density: [0.1; 3] };
    let generated =
        generate_with_noise(&stationary(1.0), PathGenConfig::default(), noise, 21).unwrap();
    assert_eq!(generated.bias_truth.len(), generated.imu.len());
    assert_eq!(
        generated.bias_truth[0].gyro_start_car_radps,
        noise.imu.gyro.bias
    );
    for (i, bias) in generated.bias_truth.iter().enumerate() {
        let ideal = generated.reference.imu[i];
        let measured = generated.imu[i];
        assert_eq!(bias.start_t_s, ideal.t_s);
        assert!((bias.end_t_s - generated.reference.end_truth[i].t_s).abs() < 1e-12);
        for axis in 0..3 {
            assert!(
                (measured.gyro_car_radps[axis]
                    - ideal.gyro_car_radps[axis]
                    - bias.gyro_mean_car_radps[axis])
                    .abs()
                    < 1e-12
            );
            assert!(
                (measured.accel_car_mps2[axis]
                    - ideal.accel_car_mps2[axis]
                    - bias.accel_mean_car_mps2[axis])
                    .abs()
                    < 1e-12
            );
        }
        if let Some(next) = generated.bias_truth.get(i + 1) {
            assert_eq!(bias.gyro_end_car_radps, next.gyro_start_car_radps);
            assert_eq!(bias.accel_end_car_mps2, next.accel_start_car_mps2);
        }
    }
}

fn sampled_endpoint_mean_moments(process: BiasProcess, duration: f64) -> [f64; 3] {
    let noise = AxisNoise {
        bias: [0.7; 3],
        bias_process: process,
        white_noise_density: [0.0; 3],
    };
    let mut rng = StdRng::seed_from_u64(183);
    let mut sums = [0.0; 3];
    let count = 20_000;
    for _ in 0..count {
        let sample = sample_bias_history(noise, 1, 1.0 / duration, &mut rng).unwrap()[0];
        let end = sample.end[0] - sample.start[0];
        let mean = sample.mean[0] - sample.start[0];
        sums[0] += end * end;
        sums[1] += mean * mean;
        sums[2] += end * mean;
    }
    sums.map(|sum| sum / f64::from(count))
}

#[test]
fn random_walk_endpoint_and_interval_mean_have_the_brownian_covariances() {
    let density = 0.3;
    for duration in [0.01, 0.2, 1.0] {
        let [endpoint, mean, cross] = sampled_endpoint_mean_moments(
            BiasProcess::RandomWalk {
                density: [density; 3],
            },
            duration,
        );
        let variance = density * density * duration;
        relative_close(endpoint, variance, 0.04);
        relative_close(mean, variance / 3.0, 0.04);
        relative_close(cross, variance / 2.0, 0.04);
    }
}

#[test]
fn gauss_markov_endpoint_and_mean_use_the_same_ou_realization() {
    let duration: f64 = 0.1;
    let tau: f64 = 0.5;
    let variance: f64 = 0.09;
    let [endpoint, mean, cross] = sampled_endpoint_mean_moments(
        BiasProcess::GaussMarkov {
            stationary_std: [variance.sqrt(); 3],
            correlation_time_s: [tau; 3],
        },
        duration,
    );
    let decay = (-duration / tau).exp();
    let expected_mean = 2.0 * variance * tau / duration.powi(2)
        * (duration - 2.0 * tau * (1.0 - decay) + 0.5 * tau * (1.0 - decay.powi(2)));
    relative_close(endpoint, variance * (1.0 - decay.powi(2)), 0.04);
    relative_close(mean, expected_mean, 0.04);
    relative_close(
        cross,
        variance * tau / duration * (1.0 - decay).powi(2),
        0.04,
    );
}

#[test]
fn ou_mean_variance_is_stable_for_short_apertures() {
    // Independent Simpson quadrature of the continuous stochastic integral.
    for x in [1e-8, 1e-4, 0.01, 0.1, 1.0, 10.0] {
        let n = 2048;
        let h = x / f64::from(n);
        let integral = (0..=n)
            .map(|i| {
                let u = f64::from(i) * h;
                let weight = if i == 0 || i == n {
                    1.0
                } else if i % 2 == 0 {
                    2.0
                } else {
                    4.0
                };
                weight * (-(-u).exp_m1()).powi(2)
            })
            .sum::<f64>()
            * h
            / 3.0;
        relative_close(ou_mean_variance_ratio(x), 2.0 * integral / (x * x), 1e-8);
    }
}

#[test]
fn changing_gyro_bias_keeps_other_sensor_noise_realizations_fixed() {
    let reference = generate(&stationary(2.0), PathGenConfig::default()).unwrap();
    let mut noise = MeasurementNoiseConfig::accuracy(ImuAccuracy::Low);
    noise.imu.gyro.bias_process = BiasProcess::Constant;
    let a = add_measurement_noise(&reference, 100.0, noise, 71).unwrap();
    noise.imu.gyro.bias_process = BiasProcess::RandomWalk { density: [0.1; 3] };
    let b = add_measurement_noise(&reference, 100.0, noise, 71).unwrap();
    for (a, b) in a.imu.iter().zip(&b.imu) {
        assert_eq!(a.accel_car_mps2, b.accel_car_mps2);
    }
    for (a, b) in a.gnss.iter().zip(&b.gnss) {
        assert_eq!(
            [a.lat_deg, a.lon_deg, a.height_m],
            [b.lat_deg, b.lon_deg, b.height_m]
        );
        assert_eq!(a.vel_ned_mps, b.vel_ned_mps);
    }
}

#[test]
fn ambiguous_or_invalid_bias_parameters_and_epochs_are_rejected() {
    let mut noise = AxisNoise::zero();
    noise.bias_process = BiasProcess::GaussMarkov {
        stationary_std: [0.1; 3],
        correlation_time_s: [f64::INFINITY; 3],
    };
    assert!(sample_bias_history(noise, 1, 100.0, &mut StdRng::seed_from_u64(1)).is_err());
    noise.bias_process = BiasProcess::RandomWalk { density: [-1.0; 3] };
    assert!(sample_bias_history(noise, 1, 100.0, &mut StdRng::seed_from_u64(1)).is_err());
    let mut reference = generate(&stationary(1.0), PathGenConfig::default()).unwrap();
    reference.end_truth[3].t_s += 0.01;
    assert!(add_measurement_noise(&reference, 100.0, MeasurementNoiseConfig::zero(), 1).is_err());
}

#[test]
fn constant_and_independent_biases_do_not_accumulate_random_walk_variance() {
    let mut noise = AxisNoise::zero();
    noise.bias = [0.1, -0.2, 0.3];
    let constant = sample_bias_history(noise, 100, 100.0, &mut StdRng::seed_from_u64(1)).unwrap();
    for sample in constant {
        assert_eq!(sample.start, noise.bias);
        assert_eq!(sample.mean, noise.bias);
        assert_eq!(sample.end, noise.bias);
    }
    noise.bias_process = BiasProcess::Independent { std: [0.2; 3] };
    let independent =
        sample_bias_history(noise, 20_000, 100.0, &mut StdRng::seed_from_u64(12)).unwrap();
    for half in independent.chunks(10_000) {
        let variance = half
            .iter()
            .map(|sample| {
                assert_eq!(sample.mean, sample.end);
                assert_eq!(sample.start, sample.mean);
                (sample.end[0] - noise.bias[0]).powi(2)
            })
            .sum::<f64>()
            / half.len() as f64;
        relative_close(variance, 0.04, 0.05);
    }
}

#[test]
fn white_noise_density_scales_with_the_actual_aperture_duration() {
    let mut noise = ImuNoiseModel::zero();
    noise.gyro.white_noise_density = [0.3; 3];
    for rate in [25.0, 100.0] {
        let ideal: Vec<_> = (0..20_000)
            .map(|i| ImuSample {
                t_s: f64::from(i) / rate,
                gyro_car_radps: [0.0; 3],
                accel_car_mps2: [0.0; 3],
            })
            .collect();
        let (samples, _) = add_imu_noise(&ideal, rate, noise, 40).unwrap();
        let variance = samples
            .iter()
            .map(|s| s.gyro_car_radps[0].powi(2))
            .sum::<f64>()
            / samples.len() as f64;
        relative_close(variance, 0.3 * 0.3 * rate, 0.04);
    }
}
