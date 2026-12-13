use sensor_fusion::align::{Align, AlignConfig, AlignWindowSummary, GRAVITY_MPS2};
use sensor_fusion::{GnssSample, ImuSample, SensorFusion};

fn assert_close(a: f32, b: f32, tol: f32, ctx: &str) {
    let d = (a - b).abs();
    assert!(d <= tol, "{ctx}: |{a} - {b}| = {d} > {tol}");
}

#[test]
fn align_gravity_seed_and_yaw_update_are_stable() {
    let cfg = AlignConfig::default();
    let mut align = Align::new(cfg);

    align
        .initialize_from_gravity([0.0, 0.0, -GRAVITY_MPS2])
        .expect("gravity tilt seed should succeed");

    assert_close(align.mount_quaternion()[0], 1.0, 1.0e-6, "tilt init q0");
    assert_close(align.mount_quaternion()[1], 0.0, 1.0e-6, "tilt init q1");
    assert_close(align.mount_quaternion()[2], 0.0, 1.0e-6, "tilt init q2");
    assert_close(align.mount_quaternion()[3], 0.0, 1.0e-6, "tilt init q3");

    let window = AlignWindowSummary {
        dt: 0.1,
        mean_gyro_b: [0.0, 0.0, 0.0],
        mean_accel_b: [1.2, 0.0, -9.80665],
        gnss_vel_prev_n: [5.0, 0.0, 0.0],
        gnss_vel_curr_n: [5.12, 0.0, 0.0],
        gnss_vel_prev_std_mps: [0.05; 3],
        gnss_vel_curr_std_mps: [0.05; 3],
        imu_sample_count: 10,
    };
    let yaw_var_before = align.covariance_vehicle()[2][2];
    let (_score, trace) = align.update_window_with_trace(&window);

    assert!(trace.after_horiz_accel.is_some());
    assert!(align.covariance_vehicle()[2][2] < yaw_var_before);
}

#[test]
fn gravity_after_initialization_cannot_refine_tilt() {
    let mut align = Align::new(AlignConfig {
        q_mount_std_rad: [0.0; 3],
        ..AlignConfig::default()
    });
    // A tilted gravity seed represents a stationary vehicle parked on a slope.
    align
        .initialize_from_gravity([0.8, -0.6, -9.75554])
        .unwrap();
    let q_before = align.mount_quaternion();
    let p_before = align.covariance_vehicle();
    let stationary = AlignWindowSummary {
        dt: 0.5,
        mean_accel_b: [0.0, 0.0, -GRAVITY_MPS2],
        imu_sample_count: 25,
        ..AlignWindowSummary::default()
    };

    // Later static gravity samples may reflect a different road slope. They
    // must neither rotate the fixed mount nor claim new tilt information.
    for _ in 0..200 {
        align.update_window(&stationary);
    }

    assert_eq!(align.mount_quaternion(), q_before);
    assert_eq!(align.covariance_vehicle(), p_before);
    assert!(!align.coarse_alignment_ready());
}

#[test]
fn straight_acceleration_observes_yaw_without_observing_tilt() {
    let mut align = Align::new(AlignConfig {
        q_mount_std_rad: [0.0; 3],
        ..AlignConfig::default()
    });
    align
        .initialize_from_gravity([0.8, -0.6, -9.75554])
        .unwrap();
    let down_before = vehicle_down_in_body(align.mount_quaternion());
    let p_before = align.covariance_vehicle();
    let straight = AlignWindowSummary {
        dt: 0.5,
        mean_accel_b: [1.0, 0.0, -GRAVITY_MPS2],
        gnss_vel_prev_n: [10.0, 0.0, 0.0],
        gnss_vel_curr_n: [10.5, 0.0, 0.0],
        gnss_vel_prev_std_mps: [0.05; 3],
        gnss_vel_curr_std_mps: [0.05; 3],
        imu_sample_count: 25,
        ..AlignWindowSummary::default()
    };

    for _ in 0..200 {
        let (_, trace) = align.update_window_with_trace(&straight);
        assert!(trace.after_horiz_accel.is_some());
        assert!(trace.after_turn_gyro.is_none());
    }

    for (actual, expected) in vehicle_down_in_body(align.mount_quaternion())
        .into_iter()
        .zip(down_before)
    {
        assert_close(
            actual,
            expected,
            2.0e-6,
            "yaw must preserve the mount down axis",
        );
    }
    assert_eq!(align.covariance_vehicle()[0][0], p_before[0][0]);
    assert_eq!(align.covariance_vehicle()[1][1], p_before[1][1]);
    assert!(align.covariance_vehicle()[2][2] < p_before[2][2]);
    assert!(!align.coarse_alignment_ready());
}

#[test]
fn turn_gyro_nhc_corrects_tilt_for_sideways_sensor_mount() {
    let mut align = Align::default();
    // Truth is a 90-degree rotation around body X. Its vehicle down axis is
    // body -Y, so both observable tilt directions cannot be represented by
    // blindly masking the body-Z correction.
    align.initialize_from_gravity([0.8, 9.75554, 0.6]).unwrap();
    let initial_down = vehicle_down_in_body(align.mount_quaternion());
    assert!(initial_down[0].abs() > 0.07);
    assert!(initial_down[2].abs() > 0.05);
    let rate = 12.0_f32.to_radians();
    let speed = 12.0;
    let dt = 0.5;
    let (sin_half_turn, cos_half_turn) = (0.5 * rate * dt).sin_cos();
    let turning = AlignWindowSummary {
        dt,
        mean_gyro_b: [0.0, -rate, 0.0],
        mean_accel_b: [0.0, GRAVITY_MPS2, speed * rate],
        gnss_vel_prev_n: [speed * cos_half_turn, -speed * sin_half_turn, 0.0],
        gnss_vel_curr_n: [speed * cos_half_turn, speed * sin_half_turn, 0.0],
        gnss_vel_prev_std_mps: [0.05; 3],
        gnss_vel_curr_std_mps: [0.05; 3],
        imu_sample_count: 25,
    };

    for _ in 0..200 {
        let (_, trace) = align.update_window_with_trace(&turning);
        assert!(trace.after_turn_gyro.is_some());
    }

    let down = vehicle_down_in_body(align.mount_quaternion());
    let norm = (down[0] * down[0] + down[1] * down[1] + down[2] * down[2]).sqrt();
    let tilt_error_deg = (-down[1] / norm).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(
        tilt_error_deg < 0.2,
        "sideways mount tilt error: {tilt_error_deg} degrees"
    );
    assert!(align.sigma_deg()[0] < 5.0);
    assert!(align.sigma_deg()[1] < 5.0);
}

fn vehicle_down_in_body([w, x, y, z]: [f32; 4]) -> [f32; 3] {
    [
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

#[test]
fn gravity_seed_duration_is_independent_of_imu_and_gnss_rates() {
    for imu_hz in [10_u32, 20, 25, 50, 100, 200] {
        for gnss_hz in [0.5_f32, 1.0, 5.0] {
            let mut fusion = SensorFusion::new();
            let mut next_gnss_t_s = 0.0;
            let mut initialized_t_s = None;
            for i in 0..=(imu_hz * 3 / 2) {
                let t_s = i as f32 / imu_hz as f32;
                while next_gnss_t_s <= t_s {
                    fusion.process_gnss(GnssSample {
                        t_s: next_gnss_t_s,
                        lat_deg: 32.0,
                        lon_deg: 120.0,
                        height_m: 20.0,
                        vel_ned_mps: [26.4, 0.0, 0.0],
                        pos_std_m: [1.0; 3],
                        vel_std_mps: [0.05; 3],
                        heading_rad: None,
                    });
                    next_gnss_t_s += 1.0 / gnss_hz;
                }
                // Zero-mean gyro vibration must not prevent a gravity seed.
                fusion.process_imu(ImuSample {
                    t_s,
                    gyro_radps: [if i % 2 == 0 { 0.02 } else { -0.02 }, 0.0, 0.0],
                    accel_mps2: [0.0, 0.0, -GRAVITY_MPS2],
                });
                if fusion.align().is_some() && initialized_t_s.is_none() {
                    initialized_t_s = Some(t_s);
                }
            }
            let initialized_t_s = initialized_t_s
                .unwrap_or_else(|| panic!("no seed at IMU {imu_hz} Hz / GNSS {gnss_hz} Hz"));
            assert!(
                (1.0..=1.0 + 1.0 / imu_hz as f32).contains(&initialized_t_s),
                "seed at {initialized_t_s} s for IMU {imu_hz} Hz / GNSS {gnss_hz} Hz"
            );
            assert!(!fusion.align().unwrap().coarse_alignment_ready());
        }
    }
}

#[test]
fn gravity_seed_does_not_average_across_an_imu_stream_gap() {
    let mut fusion = SensorFusion::new();
    for i in 0..=50 {
        fusion.process_imu(ImuSample {
            t_s: i as f32 * 0.01,
            gyro_radps: [0.0; 3],
            accel_mps2: [1.0, 0.0, -GRAVITY_MPS2],
        });
    }
    assert!(fusion.align().is_none());
    for i in 0..=100 {
        fusion.process_imu(ImuSample {
            t_s: 4.0 + i as f32 * 0.01,
            gyro_radps: [0.0; 3],
            accel_mps2: [0.0, 0.0, -GRAVITY_MPS2],
        });
        if i < 100 {
            assert!(fusion.align().is_none());
        }
    }
    let mount = fusion.align().expect("one complete second after the gap");
    for angle in &mount.mount_angles_deg()[..2] {
        assert!(
            angle.abs() < 1.0e-5,
            "stale pre-gap force contaminated tilt"
        );
    }
}
