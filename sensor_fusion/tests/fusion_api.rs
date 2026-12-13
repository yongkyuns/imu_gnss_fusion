use sensor_fusion::ekf::{IDX_POS_N, IDX_PSI_C, IDX_VEL_N};
use sensor_fusion::{FusionState, ProcessNoise};
use sensor_fusion::{
    GNSS_EVENT_POSITION_REJECTED, GnssSample, ImuSample, SensorFusion, VehicleSpeedDirection,
    VehicleSpeedSample,
};

fn gnss_sample(t_s: f32) -> GnssSample {
    GnssSample {
        t_s,
        lat_deg: 0.0,
        lon_deg: 0.0,
        height_m: 0.0,
        vel_ned_mps: [6.0, 0.0, 0.0],
        pos_std_m: [1.0, 1.0, 1.5],
        vel_std_mps: [0.2, 0.2, 0.2],
        heading_rad: Some(0.0),
    }
}

fn stationary_gnss_sample(t_s: f32) -> GnssSample {
    GnssSample {
        vel_ned_mps: [0.0, 0.0, 0.0],
        heading_rad: None,
        ..gnss_sample(t_s)
    }
}

fn auto_aligned_system() -> (SensorFusion, f32) {
    let mut system = SensorFusion::new();
    for sample in 0..=100 {
        system.process_imu(ImuSample {
            t_s: sample as f32 * 0.01,
            gyro_radps: [0.0; 3],
            accel_mps2: [0.0, 0.0, -9.80665],
        });
    }
    // Alternating constant-speed turns separate yaw from persistent tilt error.
    let mut course = 0.0_f32;
    for window in 0..200 {
        let elapsed_s = window as f32 * 0.5;
        let turn_rate = if window % 20 < 10 { 0.2 } else { -0.2 };
        if window > 0 {
            course += turn_rate * 0.5;
            for sample in 1..=50 {
                system.process_imu(ImuSample {
                    t_s: 0.5 + elapsed_s + sample as f32 * 0.01,
                    gyro_radps: [0.0, 0.0, turn_rate],
                    accel_mps2: [0.0, 5.0 * turn_rate, -9.80665],
                });
            }
        }
        let t_s = 1.0 + elapsed_s;
        let update = system.process_gnss(GnssSample {
            vel_ned_mps: [5.0 * course.cos(), 5.0 * course.sin(), 0.0],
            vel_std_mps: [0.05; 3],
            heading_rad: Some(course),
            ..gnss_sample(t_s)
        });
        if update.navigation_started {
            assert!(update.mount_ready_changed);
            assert!(system.align().is_some());
            assert!(system.align_debug().is_some());
            return (system, t_s);
        }
    }
    panic!(
        "test maneuver must complete automatic alignment handoff; sigma_deg={:?}",
        system.align().map(|align| align.sigma_deg())
    );
}

#[test]
fn resetting_coarse_alignment_does_not_revoke_running_ekf_ownership() {
    let (mut system, t_s) = auto_aligned_system();
    let current_mount = [0.5; 4];
    system.analysis_set_ekf_mount_quat(current_mount);
    let covariance_before = system.ekf().unwrap().p;

    system.set_align_config(sensor_fusion::align::AlignConfig::default());

    assert!(system.mount_ready());
    assert!(system.align().is_none());
    assert!(system.align_debug().is_none());
    assert_eq!(system.mount_q_cs(), Some(current_mount));
    assert_eq!(system.ekf().unwrap().p, covariance_before);
    let update = system.process_gnss(gnss_sample(t_s + 0.5));
    assert!(update.mount_ready);
    assert!(update.navigation_usable);
    assert!(!update.mount_ready_changed);
    assert!(!update.navigation_started);
    assert_eq!(update.mount_q_cs, Some(current_mount));
}

#[test]
fn switching_running_auto_mount_to_manual_clears_coarse_diagnostics() {
    let (mut system, t_s) = auto_aligned_system();

    system.set_misalignment([0.0, 2.0, 0.0, 0.0]);

    let manual_mount = [0.0, 1.0, 0.0, 0.0];
    assert!(system.align().is_none());
    assert!(system.align_debug().is_none());
    assert_eq!(system.mount_q_cs(), Some(manual_mount));
    let nominal = &system.ekf().unwrap().nominal;
    assert_eq!(
        [nominal.q_cs0, nominal.q_cs1, nominal.q_cs2, nominal.q_cs3],
        manual_mount
    );
    let update = system.process_gnss(gnss_sample(t_s + 0.5));
    assert!(update.mount_ready);
    assert!(update.navigation_usable);
    assert!(!update.mount_ready_changed);
    assert!(!update.navigation_started);
    assert_eq!(update.mount_q_cs, Some(manual_mount));
}

#[test]
fn coarse_diagnostics_restart_gnss_window_after_imu_gap() {
    let (mut system, t_s) = auto_aligned_system();
    let before_gap = system.align_debug().unwrap().window;
    let first_gnss = GnssSample {
        vel_ned_mps: [7.0, 1.0, 0.0],
        ..gnss_sample(t_s + 2.0)
    };
    let imu = ImuSample {
        t_s: first_gnss.t_s,
        gyro_radps: [0.0, 0.0, 0.2],
        accel_mps2: [0.0, 1.0, -9.80665],
    };
    system.process_imu(imu);
    system.process_gnss(first_gnss);

    // The first GNSS endpoint after missing IMU data starts a fresh window;
    // it must not produce a new diagnostic spanning the missing interval.
    let after_first = system.align_debug().unwrap().window;
    assert_eq!(after_first.dt, before_gap.dt);
    assert_eq!(after_first.imu_sample_count, before_gap.imu_sample_count);
    assert_eq!(after_first.gnss_vel_curr_n, before_gap.gnss_vel_curr_n);

    // Coarse means still accept 100 ms sampling, independently of the EKF's
    // 50 ms maximum propagation step.
    for sample in 1..=7 {
        system.process_imu(ImuSample {
            t_s: first_gnss.t_s + sample as f32 * 0.1,
            ..imu
        });
    }
    let second_gnss = GnssSample {
        t_s: first_gnss.t_s + 0.7,
        vel_ned_mps: [7.0, 1.7, 0.0],
        ..first_gnss
    };
    system.process_gnss(second_gnss);

    let after_second = system.align_debug().unwrap().window;
    assert_eq!(after_second.dt, second_gnss.t_s - first_gnss.t_s);
    assert_eq!(after_second.imu_sample_count, 7);
    assert_eq!(after_second.gnss_vel_prev_n, first_gnss.vel_ned_mps);
    assert_eq!(after_second.gnss_vel_curr_n, second_gnss.vel_ned_mps);
}

#[test]
fn manual_mount_initializes_ekf_from_gnss_with_live_mount_prior() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    let upd = system.process_gnss(gnss_sample(1.0));
    assert!(upd.mount_ready);
    assert!(upd.navigation_started);
    let ekf = system.ekf().unwrap();
    let expected_var = (3.0_f32.to_radians()).powi(2);
    for (i, row) in ekf.p.iter().enumerate().skip(15) {
        assert_eq!(row[i], expected_var);
    }
}

#[test]
fn manual_mount_waits_for_yaw_seed_before_ekf_initialization() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);

    let stationary = system.process_gnss(stationary_gnss_sample(1.0));
    assert!(stationary.mount_ready);
    assert!(!stationary.navigation_usable);
    assert!(!stationary.navigation_started);
    assert!(system.ekf().is_none());

    let mut moving = gnss_sample(2.0);
    moving.heading_rad = None;
    moving.vel_ned_mps = [-6.0, 0.0, 0.0];
    let no_heading = system.process_gnss(moving);
    assert!(!no_heading.navigation_usable);
    assert!(!no_heading.navigation_started);

    moving.heading_rad = Some(core::f32::consts::PI);
    moving.vel_ned_mps = [-5.5, 0.0, 0.0];
    let below_speed = system.process_gnss(moving);
    assert!(!below_speed.navigation_usable);
    assert!(!below_speed.navigation_started);

    moving.vel_ned_mps = [-6.0, 0.0, 0.0];
    let initialized = system.process_gnss(moving);
    assert!(initialized.navigation_started);
    let ekf = system.ekf().unwrap();
    assert!(ekf.nominal.car_attitude_quaternion()[3].abs() > 0.99);
}

#[test]
fn manual_mount_seed_is_normalized() {
    let system = SensorFusion::with_mount([2.0, 0.0, 0.0, 0.0]);
    assert_eq!(system.mount_q_cs(), Some([1.0, 0.0, 0.0, 0.0]));
}

#[test]
fn ekf_nhc_uses_estimated_motion_during_gnss_outage() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    system.set_nhc_update_period_s(0.0);

    let update = system.process_gnss(gnss_sample(1.0));
    assert!(update.navigation_started);

    let before = system.ekf().unwrap().update_diag.total_updates;
    let _ = system.process_imu(ImuSample {
        t_s: 2.20,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.process_imu(ImuSample {
        t_s: 2.21,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });

    assert!(system.ekf().unwrap().update_diag.total_updates > before);
}

#[test]
fn gnss_gate_events_are_returned_when_pending_gnss_is_fused() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    let update = system.process_gnss(gnss_sample(1.0));
    assert!(update.navigation_started);

    let _ = system.process_imu(ImuSample {
        t_s: 1.01,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let queued = system.process_gnss(GnssSample {
        t_s: 1.02,
        lat_deg: 0.01,
        ..gnss_sample(1.02)
    });
    assert_eq!(queued.gnss_event_mask, 0);

    let fused = system.process_imu(ImuSample {
        t_s: 1.03,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });

    assert_eq!(
        fused.gnss_event_mask & GNSS_EVENT_POSITION_REJECTED,
        GNSS_EVENT_POSITION_REJECTED
    );
}

#[test]
fn short_sleep_keeps_navigation_running() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    assert!(system.process_gnss(gnss_sample(1.0)).navigation_started);
    let _ = system.process_imu(ImuSample {
        t_s: 1.01,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.process_imu(ImuSample {
        t_s: 1.02,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.end_trip();

    let slept = system.process_imu(ImuSample {
        t_s: 600.0,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });

    assert!(slept.navigation_usable);
    assert_eq!(system.health().state, FusionState::Running);
    let ekf = system.ekf().unwrap();
    let pos_h_sigma_m = ekf.p[IDX_POS_N][IDX_POS_N]
        .max(ekf.p[IDX_POS_N + 1][IDX_POS_N + 1])
        .sqrt();
    let vel_h_sigma_mps = ekf.p[IDX_VEL_N][IDX_VEL_N]
        .max(ekf.p[IDX_VEL_N + 1][IDX_VEL_N + 1])
        .sqrt();
    assert!(
        pos_h_sigma_m < 5.0,
        "stationary short sleep should not add unbounded position uncertainty"
    );
    assert!(
        vel_h_sigma_mps < 1.0,
        "stationary short sleep should preserve usable velocity confidence"
    );
}

#[test]
fn unexpected_data_gap_reseeds_navigation_without_stale_yaw() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    assert!(system.process_gnss(gnss_sample(1.0)).navigation_started);
    let _ = system.process_imu(ImuSample {
        t_s: 1.01,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.process_imu(ImuSample {
        t_s: 1.02,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });

    let _ = system.process_imu(ImuSample {
        t_s: 180.0,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let reseeded = system.process_gnss(GnssSample {
        t_s: 180.1,
        lat_deg: 0.001,
        vel_ned_mps: [0.02, 0.0, 0.0],
        heading_rad: Some(core::f32::consts::PI),
        ..gnss_sample(180.1)
    });

    assert!(reseeded.navigation_started);
    let ekf = system.ekf().unwrap();
    assert!(
        ekf.nominal.pn > 100.0,
        "post-gap GNSS position should reacquire instead of being rejected"
    );
    assert!(
        ekf.nominal.car_attitude_quaternion()[3].abs() < 0.5,
        "stale low-speed GNSS heading must not flip yaw during reacquisition"
    );
    assert!(
        ekf.car_attitude_covariance()[2][2].sqrt().to_degrees() >= 40.0,
        "yaw should remain uncertain when the gap contradicted stationary sleep"
    );
}

#[test]
fn declared_trip_sleep_rejects_large_gnss_position_jump() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    assert!(system.process_gnss(gnss_sample(1.0)).navigation_started);
    let _ = system.process_imu(ImuSample {
        t_s: 1.01,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.process_imu(ImuSample {
        t_s: 1.02,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.end_trip();

    let slept = system.process_imu(ImuSample {
        t_s: 180.0,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    assert!(slept.navigation_usable);

    let _ = system.process_gnss(GnssSample {
        t_s: 180.03,
        lat_deg: 0.001,
        vel_ned_mps: [0.02, 0.0, 0.0],
        heading_rad: Some(core::f32::consts::PI),
        ..gnss_sample(180.03)
    });
    let fused = system.process_imu(ImuSample {
        t_s: 180.04,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });

    assert_eq!(
        fused.gnss_event_mask & GNSS_EVENT_POSITION_REJECTED,
        GNSS_EVENT_POSITION_REJECTED
    );
    assert!(
        system.ekf().unwrap().nominal.pn < 50.0,
        "declared stationary sleep should not accept a large reported-accurate GNSS jump"
    );
}

#[test]
fn medium_sleep_enters_degraded_dead_reckoning_until_gnss_recovers() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    assert!(system.process_gnss(gnss_sample(1.0)).navigation_started);
    let _ = system.process_imu(ImuSample {
        t_s: 1.01,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.process_imu(ImuSample {
        t_s: 1.02,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.end_trip();

    let _ = system.process_imu(ImuSample {
        t_s: 1200.0,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let health = system.health();
    assert_eq!(health.state, FusionState::DegradedDeadReckoning);
    assert!(health.degraded);
    assert!(health.navigation_usable);
    let ekf = system.ekf().unwrap();
    let pos_h_sigma_m = ekf.p[IDX_POS_N][IDX_POS_N]
        .max(ekf.p[IDX_POS_N + 1][IDX_POS_N + 1])
        .sqrt();
    let yaw_sigma_deg = ekf.car_attitude_covariance()[2][2].sqrt().to_degrees();
    assert!(
        pos_h_sigma_m < 10.0,
        "stationary medium sleep should stay within bounded position aging"
    );
    assert!(
        yaw_sigma_deg < 10.0,
        "stationary medium sleep should not quickly destroy yaw confidence"
    );

    let _ = system.process_gnss(gnss_sample(1200.01));
    let _ = system.process_imu(ImuSample {
        t_s: 1200.02,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    assert_eq!(system.health().state, FusionState::Running);
}

#[test]
fn medium_sleep_with_unusable_covariance_waits_for_gnss_reseed() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    assert!(system.process_gnss(gnss_sample(1.0)).navigation_started);
    let _ = system.process_imu(ImuSample {
        t_s: 1.01,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.process_imu(ImuSample {
        t_s: 1.02,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.end_trip();

    system.analysis_set_ekf_attitude_roll_pitch_covariance(10.0_f32.to_radians());
    let slept = system.process_imu(ImuSample {
        t_s: 1200.0,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });

    assert!(!slept.navigation_usable);
    assert_eq!(system.health().state, FusionState::AwaitingGnssReseed);
    assert!(system.ekf().is_none());

    let reseeded = system.process_gnss(gnss_sample(1200.1));
    assert!(reseeded.navigation_usable);
    assert!(reseeded.navigation_started);
    assert_eq!(system.health().state, FusionState::Running);
}

#[test]
fn long_sleep_makes_navigation_unusable_until_gnss_reseed() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    assert!(system.process_gnss(gnss_sample(1.0)).navigation_started);
    let _ = system.process_imu(ImuSample {
        t_s: 1.01,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let _ = system.end_trip();

    let slept = system.process_imu(ImuSample {
        t_s: 4000.0,
        gyro_radps: [0.0, 0.0, 0.0],
        accel_mps2: [0.0, 0.0, -9.80665],
    });
    let health = system.health();
    assert_eq!(health.state, FusionState::AwaitingGnssReseed);
    assert!(!health.navigation_usable);
    assert!(!slept.navigation_usable);
    assert!(system.ekf().is_none());

    let reseeded = system.process_gnss(gnss_sample(4000.1));
    assert!(reseeded.navigation_usable);
    assert!(reseeded.navigation_started);
    assert_eq!(system.health().state, FusionState::Running);
    assert!(system.ekf().is_some());
}

#[test]
fn vehicle_speed_sample_pulls_forward_velocity_upward() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    let upd = system.process_gnss(gnss_sample(1.0));
    assert!(upd.navigation_started);
    let vn_before = system.ekf().unwrap().nominal.vn;
    let _ = system.process_vehicle_speed(VehicleSpeedSample {
        t_s: 1.1,
        speed_mps: 7.0,
        direction: VehicleSpeedDirection::Forward,
    });
    let vn_after = system.ekf().unwrap().nominal.vn;
    assert!(vn_after > vn_before);
    assert!(vn_after < 7.0);
}

#[test]
fn zero_velocity_update_does_not_inject_mount_error() {
    const DIAG_ZERO_VEL: usize = 2;
    const DIAG_ZERO_VEL_D: usize = 8;

    let mut ekf = sensor_fusion::ekf::Filter::new(ProcessNoise::default());
    {
        let raw = ekf.raw_mut();
        raw.nominal.vn = 0.7;
        raw.nominal.ve = -0.3;
        raw.nominal.vd = 0.2;
        raw.p = [[0.0; 18]; 18];
        for (i, row) in raw.p.iter_mut().enumerate() {
            row[i] = 0.1;
        }
        raw.p[IDX_VEL_N][IDX_PSI_C] = 0.02;
        raw.p[IDX_PSI_C][IDX_VEL_N] = 0.02;
        raw.p[IDX_VEL_N + 1][IDX_PSI_C + 1] = -0.015;
        raw.p[IDX_PSI_C + 1][IDX_VEL_N + 1] = -0.015;
        raw.p[IDX_VEL_N + 2][IDX_PSI_C + 2] = 0.01;
        raw.p[IDX_PSI_C + 2][IDX_VEL_N + 2] = 0.01;
    }

    let q_cs_before = {
        let n = &ekf.raw().nominal;
        [n.q_cs0, n.q_cs1, n.q_cs2, n.q_cs3]
    };
    let mount_cov_before = [
        ekf.raw().p[IDX_PSI_C][IDX_PSI_C],
        ekf.raw().p[IDX_PSI_C + 1][IDX_PSI_C + 1],
        ekf.raw().p[IDX_PSI_C + 2][IDX_PSI_C + 2],
    ];

    ekf.fuse_zero_vel(0.01);

    let raw = ekf.raw();
    let n = &raw.nominal;
    assert_ne!(n.vn, 0.7);
    assert_ne!(n.ve, -0.3);
    assert_ne!(n.vd, 0.2);
    assert_eq!([n.q_cs0, n.q_cs1, n.q_cs2, n.q_cs3], q_cs_before);
    assert_eq!(
        [
            raw.p[IDX_PSI_C][IDX_PSI_C],
            raw.p[IDX_PSI_C + 1][IDX_PSI_C + 1],
            raw.p[IDX_PSI_C + 2][IDX_PSI_C + 2]
        ],
        mount_cov_before
    );
    assert_eq!(raw.update_diag.sum_abs_dx_mount_norm[DIAG_ZERO_VEL], 0.0);
    assert_eq!(raw.update_diag.sum_abs_dx_mount_norm[DIAG_ZERO_VEL_D], 0.0);
    assert_eq!(raw.update_diag.last_dx_psi_cx, 0.0);
    assert_eq!(raw.update_diag.last_dx_psi_cy, 0.0);
    assert_eq!(raw.update_diag.last_dx_psi_cz, 0.0);
}

#[test]
fn unknown_direction_uses_predicted_sign_when_state_is_confident() {
    let mut system = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
    let mut gnss = gnss_sample(1.0);
    gnss.vel_ned_mps = [-6.0, 0.0, 0.0];
    gnss.heading_rad = Some(core::f32::consts::PI);
    let upd = system.process_gnss(gnss);
    assert!(upd.navigation_started);
    let vn_before = system.ekf().unwrap().nominal.vn;
    let _ = system.process_vehicle_speed(VehicleSpeedSample {
        t_s: 1.1,
        speed_mps: 7.0,
        direction: VehicleSpeedDirection::Unknown,
    });
    let vn_after = system.ekf().unwrap().nominal.vn;
    assert!(vn_after < vn_before);
    assert!(vn_after > -7.0);
}

#[test]
fn internal_alignment_tilt_initializes_mount_estimate() {
    let mut system = SensorFusion::new();
    let _ = system.process_gnss(stationary_gnss_sample(0.0));
    for i in 0..120 {
        let t_s = 0.01 * i as f32;
        let _ = system.process_imu(ImuSample {
            t_s,
            gyro_radps: [0.0, 0.0, 0.0],
            accel_mps2: [0.0, 0.0, -9.80665],
        });
    }
    let _ = system.process_gnss(stationary_gnss_sample(1.2));
    assert!(system.mount_q_cs().is_some());
    assert!(system.align().is_some());
}
