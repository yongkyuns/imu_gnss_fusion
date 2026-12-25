//! End-to-end recovery of an independently simulated IMU-to-rear-axle lever.
use anyhow::{Result, ensure};
use fusion_tools::datasets::generic_replay::{
    GenericGnssSample, GenericImuSample, fusion_gnss_sample, fusion_imu_sample,
};
use fusion_tools::datasets::synthetic_replay::{GnssSample, ImuSample, TruthSample};
use fusion_tools::eval::consistency::{Scenario, trajectory};
use fusion_tools::eval::gnss_ins::{quat_conj, quat_from_rpy_deg, quat_rotate};
use fusion_tools::eval::replay::{ReplayEvent, for_each_event};
use fusion_tools::synthetic::gnss_ins_path::{
    GeneratedPath, GpsNoiseModel, ImuAccuracy, MeasurementNoiseConfig, add_measurement_noise,
};
use fusion_tools::synthetic::rigid_body::RigidBodySample;
use fusion_tools::visualizer::math::{ecef_to_lla, ecef_to_ned_matrix};
use sensor_fusion::navigation::state::ErrorIndex;
use sensor_fusion::{Config, MountMode, SensorFusion};
use stack_algebra::robotics::Rotation;
use stack_algebra::{Matrix, Quaternion, Vector};

const IMU_HZ: usize = 100;
const GNSS_HZ: usize = 2;
const DURATION_S: usize = 600;
const IDENTITY: [f64; 4] = [1., 0., 0., 0.];
const DISTANCE_TOLERANCE_M: f64 = 0.10;

fn point_truth(time: f64, motion: &RigidBodySample, offset: [f64; 3]) -> TruthSample {
    let point = motion.point(offset);
    let (lat_deg, lon_deg, height_m) = ecef_to_lla(point.position_ecef_m);
    let c_ne = ecef_to_ned_matrix(lat_deg, lon_deg);
    let c_nc = c_ne * Matrix::from_rows(motion.car_to_ecef);
    TruthSample {
        t_s: time,
        lat_deg,
        lon_deg,
        height_m,
        vel_ned_mps: (c_ne * Vector::from_array(point.velocity_ecef_mps)).into_array(),
        q_nc: Quaternion::from_rotation_matrix(&c_nc)
            .unwrap()
            .into_array(),
    }
}

fn generate(distance: f64) -> GeneratedPath {
    // The rear axle follows the path with zero lateral velocity. Both sensors
    // are physically located distance metres ahead of it, including lever
    // velocity and rotational acceleration. The filter never receives distance.
    let offset = [distance, 0., 0.];
    let mut path = GeneratedPath {
        imu: Vec::new(),
        gnss: Vec::new(),
        truth: Vec::new(),
        end_truth: Vec::new(),
    };
    for i in 0..DURATION_S * IMU_HZ {
        let start = i as f64 / IMU_HZ as f64;
        let end = (i + 1) as f64 / IMU_HZ as f64;
        let a = trajectory(Scenario::Startup, start);
        let b = trajectory(Scenario::Startup, (start + end) / 2.);
        let c = trajectory(Scenario::Startup, end);
        let start_truth = point_truth(start, &a, offset);
        let end_truth = point_truth(end, &c, offset);
        let mut gyro = [0.; 3];
        let mut accel = [0.; 3];
        // Simpson integration of the independent physical IMU interval mean.
        for (motion, weight) in [(a, 1. / 6.), (b, 4. / 6.), (c, 1. / 6.)] {
            let imu = motion.imu(offset, IDENTITY).unwrap();
            for axis in 0..3 {
                gyro[axis] += weight * imu.gyro_sensor_radps[axis];
                accel[axis] += weight * imu.accel_sensor_mps2[axis];
            }
        }
        path.imu.push(ImuSample {
            t_s: start,
            gyro_car_radps: gyro,
            accel_car_mps2: accel,
        });
        path.truth.push(start_truth);
        path.end_truth.push(end_truth);
        if i % (IMU_HZ / GNSS_HZ) == 0 {
            path.gnss.push(GnssSample {
                t_s: start,
                lat_deg: start_truth.lat_deg,
                lon_deg: start_truth.lon_deg,
                height_m: start_truth.height_m,
                vel_ned_mps: start_truth.vel_ned_mps,
            });
        }
    }
    path
}

#[derive(Clone, Copy, Debug)]
struct Case {
    distance_m: f64,
    noise: Option<u64>,
    known_mount: bool,
    prior_m: f32,
    prior_sigma_m: f32,
}

fn check(case: Case) -> Result<()> {
    let noise = if case.noise.is_some() {
        MeasurementNoiseConfig::accuracy(ImuAccuracy::Mid)
    } else {
        MeasurementNoiseConfig::zero()
    };
    let measured = add_measurement_noise(
        &generate(case.distance_m),
        IMU_HZ as f64,
        noise,
        case.noise.unwrap_or(0),
    )?;
    let gps = noise.gps.unwrap_or(GpsNoiseModel {
        pos_std_m: [0.5; 3],
        vel_std_mps: [0.2; 3],
    });
    let mount = quat_from_rpy_deg(5., -4., 12.);
    let mut imu: Vec<_> = measured
        .imu
        .iter()
        .enumerate()
        .map(|(i, s)| GenericImuSample {
            t_s: (i + 1) as f64 / IMU_HZ as f64,
            gyro_radps: quat_rotate(quat_conj(mount), s.gyro_car_radps),
            accel_mps2: quat_rotate(quat_conj(mount), s.accel_car_mps2),
        })
        .collect();
    // The first boundary establishes the start of the first aperture.
    imu.insert(0, GenericImuSample { t_s: 0., ..imu[0] });
    let gnss: Vec<_> = measured
        .gnss
        .iter()
        .map(|s| GenericGnssSample {
            t_s: s.t_s,
            lat_deg: s.lat_deg,
            lon_deg: s.lon_deg,
            height_m: s.height_m,
            vel_ned_mps: s.vel_ned_mps,
            pos_std_m: gps.pos_std_m,
            vel_std_mps: gps.vel_std_mps,
            velocity_covariance_offdiag: [0.; 3],
            course_rad: None,
            independent_heading_rad: None,
        })
        .collect();
    let mut config = Config::default();
    config.timing.buffer_latency_s = 0.;
    if case.known_mount {
        config.initialization.mount_mode =
            MountMode::Manual(Rotation::new(mount.map(|x| x as f32)).unwrap());
    }
    config.initialization.rear_axle_distance_m = case.prior_m;
    config.initialization.prior_std[ErrorIndex::REAR_DISTANCE] = case.prior_sigma_m;
    let mut fusion = SensorFusion::with_config(config).unwrap();
    let mut init = None;
    let mut estimates = Vec::new();
    for_each_event(&imu, &gnss, |event| -> Result<()> {
        match event {
            ReplayEvent::Gnss(_, sample) => {
                let update = fusion.process_gnss(fusion_gnss_sample(*sample));
                ensure!(
                    update.error.is_none(),
                    "{case:?}: GNSS at {}: {:?}",
                    sample.t_s,
                    update.error
                );
            }
            ReplayEvent::Imu(_, sample) => {
                ensure!(
                    fusion.ingest_imu(fusion_imu_sample(*sample)).is_ok(),
                    "{case:?}: IMU at {}",
                    sample.t_s
                );
                if let Some(nav) = fusion.navigation() {
                    let epoch = nav.epoch_s();
                    init.get_or_insert(epoch);
                    if estimates.last().is_none_or(|(t, _, _)| epoch >= t + 0.999) {
                        let estimate = f64::from(nav.state().rear_distance_m);
                        let sigma = f64::from(
                            nav.current_covariance().unwrap().variances()
                                [ErrorIndex::REAR_DISTANCE]
                                .sqrt(),
                        );
                        ensure!(
                            estimate.is_finite() && sigma.is_finite() && sigma > 0.,
                            "{case:?}: invalid estimate at {epoch}"
                        );
                        estimates.push((epoch, estimate, sigma));
                    }
                }
            }
        }
        Ok(())
    })?;
    ensure!(
        fusion.end_trip().error.is_none(),
        "{case:?}: trip completion failed"
    );
    ensure!(
        fusion.health().navigation_usable,
        "{case:?}: navigation unusable, init={init:?}"
    );
    ensure!(
        init.is_some_and(|t| t <= 60.),
        "{case:?}: navigation failed to initialize within the first figure eight"
    );
    let (end, final_estimate, sigma) = *estimates.last().unwrap();
    ensure!(end >= DURATION_S as f64 - 1., "{case:?}: incomplete replay");
    let tail: Vec<_> = estimates
        .iter()
        .filter(|(t, _, _)| *t >= end - 60.)
        .collect();
    let mean = tail.iter().map(|(_, estimate, _)| estimate).sum::<f64>() / tail.len() as f64;
    let max_error = tail
        .iter()
        .map(|(_, estimate, _)| (estimate - case.distance_m).abs())
        .fold(0., f64::max);
    let settled_since = estimates
        .iter()
        .rev()
        .take_while(|(_, estimate, _)| (estimate - case.distance_m).abs() <= DISTANCE_TOLERANCE_M)
        .last()
        .map(|(t, _, _)| *t);
    println!(
        "{case:?}: init={init:?}, settled since={settled_since:?} s, tail mean={mean:.3} m, tail max error={max_error:.3} m, final={final_estimate:.3} m, sigma={sigma:.3} m"
    );
    ensure!(
        max_error <= DISTANCE_TOLERANCE_M,
        "{case:?}: estimate exceeded {DISTANCE_TOLERANCE_M} m error in the final minute"
    );
    ensure!(
        sigma < 0.10 && sigma < f64::from(case.prior_sigma_m) / 2.,
        "{case:?}: uncertainty did not decrease substantially"
    );
    Ok(())
}

#[test]
#[ignore = "end-to-end synthetic rear-axle campaign; run in release mode"]
fn synthetic_rear_axle_distance_converges() -> Result<()> {
    let base = Case {
        distance_m: 1.5,
        noise: None,
        known_mount: true,
        prior_m: 0.,
        prior_sigma_m: Config::default().initialization.prior_std[ErrorIndex::REAR_DISTANCE],
    };
    for case in [
        base,
        Case {
            distance_m: 2.5,
            ..base
        },
        Case {
            distance_m: 0.,
            prior_m: 1.5,
            ..base
        },
        Case {
            noise: Some(7),
            ..base
        },
        Case {
            noise: Some(19),
            ..base
        },
        Case {
            noise: Some(7),
            known_mount: false,
            ..base
        },
        Case {
            noise: Some(7),
            distance_m: 2.5,
            ..base
        },
        Case {
            noise: Some(7),
            distance_m: 2.5,
            prior_sigma_m: 1.,
            ..base
        },
    ] {
        check(case)?;
    }
    Ok(())
}
