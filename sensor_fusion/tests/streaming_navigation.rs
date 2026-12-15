//! Acquisition-time scheduler tests through the public streaming facade.
//!
//! Scheduler tests use a supplied joint prior and compare event ordering with
//! the direct navigation filter. Automatic alignment tests use independently
//! generated physical motion; true rotations are used only for assertions.

use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::geodetic::{self, Car, Ecef, Ned, Rotation, Sensor, Vector3};
use sensor_fusion::navigation::prediction::{self, ImuInput};
use sensor_fusion::navigation::{
    ConstraintValidity, GnssObservation, ImuInterval, MeasurementCovariance, NavigationFilter,
    NominalState, Observations, SpectralDensity,
};
use sensor_fusion::{Config, GnssSample, ImuSample, RuntimeError, SensorFusion, VelocityMode};
use stack_algebra::{Factor, Matrix, Vector};

fn fixture(
    epoch_s: f64,
    latency_s: f64,
    delay_s: f32,
) -> (Config, NominalState, Udu<21>, ImuInput) {
    assert!(epoch_s.is_finite());
    let mut config = Config::default();
    // Keep the low-level streaming fixtures at their original cadence.
    config.filter.pseudo_measurement_stride = core::num::NonZeroU16::new(1).unwrap();
    config.timing.buffer_latency_s = latency_s;
    // Scheduler and local gravity-prior tests supply a local installation prior.
    // Automatic global alignment has its own end-to-end tests below.
    config.initialization.mount_mode = sensor_fusion::MountMode::Manual(Rotation::identity());
    config.constraints.rear_axle = false;
    config.constraints.gyro_turn = false;
    config.filter.noise.bias_clock =
        SpectralDensity::diagonal(Vector::from_array([0.; 7])).unwrap();
    config.filter.calibration.time_offset = false;
    let q_en = geodetic::ned_to_ecef(0., 0.).unwrap();
    let state = NominalState {
        x_e: geodetic::geodetic_to_ecef(0., 0., 0.).unwrap(),
        v_e: Vector3::from_array([0.; 3]),
        q_es: q_en.compose(&Rotation::<Ned, Sensor>::identity()),
        b_f: Vector3::from_array([0.; 3]),
        b_omega: Vector3::from_array([0.; 3]),
        q_cs: Rotation::<Car, Sensor>::identity(),
        delay_s,
        height_m: 0.,
        rear_distance_m: 0.,
    };
    let raw = ImuInput {
        specific_force: state
            .q_es
            .inverse()
            .rotate(-prediction::gravity(state.x_e).0),
        angular_rate: state.q_es.inverse().rotate(geodetic::EARTH_RATE),
    };
    let mut variance = [1e-6; 21];
    variance[..3].fill(4.);
    variance[3..6].fill(0.1);
    variance[18..].fill(0.);
    (
        config,
        state,
        Udu::from_diagonal(Vector::from_array(variance)).unwrap(),
        raw,
    )
}

fn imu(t_s: f64, raw: ImuInput) -> ImuSample {
    ImuSample {
        t_s,
        gyro_radps: raw.angular_rate,
        accel_mps2: raw.specific_force,
    }
}

fn fix(t_s: f64) -> GnssSample {
    GnssSample {
        t_s,
        lat_deg: 0.,
        lon_deg: 0.,
        height_m: 0.1,
        vel_ned_mps: Vector3::from_array([0.; 3]),
        velocity_mode: VelocityMode::ThreeDimensional,
        velocity_covariance_ned: None,
        pos_std_m: Vector::from_array([1., 1.5, 2.]),
        vel_std_mps: Vector::from_array([0.1, 0.15, 0.2]),
        heading_rad: None,
    }
}

fn receiver(sample: GnssSample) -> GnssObservation {
    let q_en =
        geodetic::ned_to_ecef(sample.lat_deg.to_radians(), sample.lon_deg.to_radians()).unwrap();
    let c = q_en.matrix();
    let mut covariance = [[0.; 6]; 6];
    for (base, sigma) in [(0, sample.pos_std_m), (3, sample.vel_std_mps)] {
        for row in 0..3 {
            for col in row..3 {
                let element = (0..3)
                    .map(|axis| c[(row, axis)] * sigma[axis] * sigma[axis] * c[(col, axis)])
                    .sum();
                covariance[base + row][base + col] = element;
                covariance[base + col][base + row] = element;
            }
        }
    }
    GnssObservation {
        velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
        stamp_s: sample.t_s,
        position_e: geodetic::geodetic_to_ecef(
            sample.lat_deg.to_radians(),
            sample.lon_deg.to_radians(),
            sample.height_m,
        )
        .unwrap(),
        velocity_e: q_en.rotate(sample.vel_ned_mps),
        covariance: MeasurementCovariance::correlated(Matrix::from_rows(covariance)).unwrap(),
    }
}

fn assert_same_navigation(stream: &SensorFusion, direct: &NavigationFilter) {
    let actual = stream.navigation().unwrap();
    assert_eq!(actual.epoch_s(), direct.epoch_s());
    assert_eq!(actual.state(), direct.state());
    assert_eq!(
        actual.covariance().to_covariance(),
        direct.covariance().to_covariance()
    );
}

#[test]
fn current_epoch_outputs_forecast_pending_covariance_without_committing_it() {
    assert!(SensorFusion::new().navigation_snapshot().unwrap().is_none());
    let (config, state, prior, raw) = fixture(0., 0., 0.);
    let mut observed = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    let mut commit_config = config;
    commit_config.filter.covariance_stride = core::num::NonZeroU16::new(3).unwrap();
    let mut committed = SensorFusion::from_prior(commit_config, state, prior, 0.).unwrap();
    for step in 1..=3 {
        let sample = imu(f64::from(step) * 0.01, raw);
        assert_eq!(observed.process_imu(sample).error, None);
        assert_eq!(committed.process_imu(sample).error, None);
    }
    let stored = observed.navigation().unwrap().covariance().to_covariance();
    assert_eq!(stored, prior.to_covariance());
    let snapshot = observed.navigation_snapshot().unwrap().unwrap();
    assert_eq!(snapshot.epoch_s, 0.03);
    assert_eq!(snapshot.state, *observed.navigation().unwrap().state());
    assert_eq!(
        snapshot.covariance,
        committed.navigation().unwrap().covariance().to_covariance()
    );
    assert_ne!(snapshot.covariance, stored);
    let output = observed.solution().unwrap();
    let expected = committed.solution().unwrap();
    assert_eq!(output.epoch_s, snapshot.epoch_s);
    assert_eq!(output.covariance, expected.covariance);
    assert_eq!(
        observed.navigation().unwrap().covariance().to_covariance(),
        stored
    );
}

#[test]
fn observer_sees_each_committed_interval_once_without_changing_the_filter() {
    let (config, state, prior, raw) = fixture(0., 0.05, 0.);
    let mut observed = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    let mut ordinary = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    let mut snapshots = Vec::new();
    let gnss = fix(0.025);
    for step in 0..=12 {
        if step == 4 {
            assert_eq!(observed.process_gnss(gnss).error, None);
            assert_eq!(ordinary.process_gnss(gnss).error, None);
        }
        let sample = imu(f64::from(step) * 0.01, raw);
        let update = observed.process_imu_with_observer(sample, |fusion, report| {
            let snapshot = fusion.navigation_snapshot().unwrap().unwrap();
            assert_eq!(snapshot.epoch_s, report.epoch_s);
            assert_eq!(fusion.diagnostics().unwrap().epoch_s, report.epoch_s);
            snapshots.push((snapshot, *report));
        });
        assert_eq!(update.error, None);
        assert_eq!(ordinary.process_imu(sample).error, None);
        assert_same_navigation(&observed, ordinary.navigation().unwrap());
        if step == 3 {
            assert_eq!(
                observed
                    .process_imu_with_observer(sample, |_, _| panic!("duplicate emitted a step"))
                    .error,
                Some(RuntimeError::NonMonotonicInput)
            );
        }
    }
    assert!(
        snapshots.len() < 12,
        "latency must leave buffered intervals"
    );
    assert_eq!(
        observed
            .end_trip_with_observer(|fusion, report| {
                snapshots.push((fusion.navigation_snapshot().unwrap().unwrap(), *report));
            })
            .error,
        None
    );
    assert_eq!(ordinary.end_trip().error, None);
    assert_same_navigation(&observed, ordinary.navigation().unwrap());
    assert_eq!(snapshots.len(), 12);
    assert_eq!(
        observed
            .end_trip_with_observer(|_, _| panic!("drained stream emitted twice"))
            .error,
        None
    );

    let mut direct = NavigationFilter::new(config.filter, state, prior, 0.).unwrap();
    for (index, (snapshot, report)) in snapshots.iter().enumerate() {
        let interval = ImuInterval {
            start_s: index as f64 * 0.01,
            end_s: (index + 1) as f64 * 0.01,
            input: raw,
        };
        let expected = direct
            .step(
                interval,
                Observations {
                    gnss: (index == 2).then_some(receiver(gnss)),
                    constraints: ConstraintValidity::default(),
                },
            )
            .unwrap();
        assert_eq!(report.epoch_s, expected.epoch_s);
        assert_eq!(report.correction, expected.correction);
        assert_eq!(
            report.diagnostics.accepted_mask(),
            expected.diagnostics.accepted_mask()
        );
        assert_eq!(snapshot.state, *direct.state());
        assert_eq!(
            snapshot.covariance,
            direct.current_covariance().unwrap().to_covariance()
        );
    }
}

#[test]
fn late_arrival_inside_buffer_matches_direct_physical_epoch_processing() {
    for delay in [0., 0.005, -0.005] {
        let (config, state, prior, raw) = fixture(0., 0.05, delay);
        let mut streaming = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
        let mut direct = NavigationFilter::new(config.filter, state, prior, 0.).unwrap();
        assert_eq!(streaming.process_imu(imu(0., raw)).error, None);
        for step in 1..=3 {
            assert_eq!(
                streaming
                    .process_imu(imu(f64::from(step) * 0.01, raw))
                    .error,
                None
            );
        }
        let gnss = fix(0.025 + f64::from(delay));
        assert_eq!(streaming.process_gnss(gnss).error, None);
        // Rejected duplicate must not produce another receiver likelihood.
        assert_eq!(
            streaming.process_gnss(gnss).error,
            Some(RuntimeError::NonMonotonicInput)
        );
        for step in 4..=12 {
            assert_eq!(
                streaming
                    .process_imu(imu(f64::from(step) * 0.01, raw))
                    .error,
                None
            );
        }
        assert!(streaming.navigation().unwrap().epoch_s() <= 0.07);
        assert_eq!(streaming.end_trip().error, None);
        for step in 1..=12 {
            direct
                .step(
                    ImuInterval {
                        start_s: f64::from(step - 1) * 0.01,
                        end_s: f64::from(step) * 0.01,
                        input: raw,
                    },
                    Observations {
                        gnss: (step == 3).then_some(receiver(gnss)),
                        constraints: ConstraintValidity::default(),
                    },
                )
                .unwrap();
        }
        assert_same_navigation(&streaming, &direct);
        let covariance = streaming.navigation().unwrap().covariance().to_covariance();
        let accepted_state = *streaming.navigation().unwrap().state();
        assert_eq!(streaming.end_trip().error, None);
        assert_eq!(streaming.navigation().unwrap().state(), &accepted_state);
        assert_eq!(
            streaming.navigation().unwrap().covariance().to_covariance(),
            covariance
        );
    }
}

#[test]
fn exact_boundary_fix_is_consumed_once() {
    let (config, state, prior, raw) = fixture(0., 0.05, 0.);
    let mut streaming = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    let mut direct = NavigationFilter::new(config.filter, state, prior, 0.).unwrap();
    assert_eq!(streaming.process_imu(imu(0., raw)).error, None);
    assert_eq!(streaming.process_imu(imu(0.01, raw)).error, None);
    assert_eq!(streaming.process_gnss(fix(0.02)).error, None);
    for end in [0.02, 0.03] {
        assert_eq!(streaming.process_imu(imu(end, raw)).error, None);
    }
    assert_eq!(streaming.end_trip().error, None);
    for (start, end) in [(0., 0.01), (0.01, 0.02), (0.02, 0.03)] {
        direct
            .step(
                ImuInterval {
                    start_s: start,
                    end_s: end,
                    input: raw,
                },
                Observations {
                    gnss: (end == 0.02).then_some(receiver(fix(0.02))),
                    constraints: ConstraintValidity::default(),
                },
            )
            .unwrap();
    }
    assert_same_navigation(&streaming, &direct);
}

#[test]
fn epoch_precision_preserves_100_hz_intervals_at_large_absolute_times() {
    let epoch = 1_800_000_000.25;
    let (config, state, prior, raw) = fixture(epoch, 0.05, 0.);
    let mut streaming = SensorFusion::from_prior(config, state, prior, epoch).unwrap();
    let mut direct = NavigationFilter::new(config.filter, state, prior, epoch).unwrap();
    assert_eq!(streaming.process_imu(imu(epoch, raw)).error, None);
    for step in 1..=20 {
        let start = epoch + f64::from(step - 1) * 0.01;
        let end = epoch + f64::from(step) * 0.01;
        assert_eq!(streaming.process_imu(imu(end, raw)).error, None);
        direct
            .step(
                ImuInterval {
                    start_s: start,
                    end_s: end,
                    input: raw,
                },
                Observations::default(),
            )
            .unwrap();
    }
    assert_eq!(streaming.end_trip().error, None);
    assert_same_navigation(&streaming, &direct);
    assert_eq!(streaming.solution().unwrap().epoch_s, epoch + 0.2);
}

#[test]
fn nonfinite_packets_and_late_gnss_do_not_poison_subsequent_input() {
    let (config, state, prior, raw) = fixture(0., 0., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    assert_eq!(stream.process_imu(imu(0.01, raw)).error, None);
    let covariance = stream.navigation().unwrap().covariance().to_covariance();
    let mut bad_imu = imu(0.02, raw);
    bad_imu.accel_mps2[1] = f32::NAN;
    assert_eq!(
        stream.process_imu(bad_imu).error,
        Some(RuntimeError::InvalidInput)
    );
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.01);
    assert_eq!(
        stream.navigation().unwrap().covariance().to_covariance(),
        covariance
    );
    assert_eq!(stream.process_imu(imu(0.02, raw)).error, None);
    assert_eq!(
        stream.process_gnss(fix(0.01)).error,
        Some(RuntimeError::ObservationTooLate)
    );
    let mut bad_gnss = fix(0.03);
    bad_gnss.pos_std_m[0] = f32::INFINITY;
    assert_eq!(
        stream.process_gnss(bad_gnss).error,
        Some(RuntimeError::InvalidInput)
    );
    assert!(stream.health().navigation_usable);
    assert_eq!(stream.process_gnss(fix(0.03)).error, None);
    assert_eq!(stream.process_imu(imu(0.03, raw)).error, None);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.03);
    assert_eq!(stream.diagnostics().unwrap().diagnostics.accepted_rows, 6);
}

#[test]
fn imu_buffer_full_rejects_without_consuming_the_retriable_sample() {
    let (config, state, prior, raw) = fixture(0., 100., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    for step in 1..=64 {
        assert_eq!(
            stream.process_imu(imu(f64::from(step) * 0.01, raw)).error,
            None
        );
    }
    let rejected = imu(0.65, raw);
    assert_eq!(
        stream.process_imu(rejected).error,
        Some(RuntimeError::BufferFull)
    );
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.);
    assert_eq!(stream.end_trip().error, None);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.64);
    assert_eq!(stream.process_imu(rejected).error, None);
    assert_eq!(stream.end_trip().error, None);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.65);
}

#[test]
fn gnss_buffer_full_does_not_consume_the_retriable_packet() {
    let (config, state, prior, raw) = fixture(0., 100., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    for step in 1..=8 {
        assert_eq!(stream.process_gnss(fix(f64::from(step) * 0.01)).error, None);
    }
    let rejected = fix(0.09);
    assert_eq!(
        stream.process_gnss(rejected).error,
        Some(RuntimeError::BufferFull)
    );
    for step in 1..=8 {
        assert_eq!(
            stream.process_imu(imu(f64::from(step) * 0.01, raw)).error,
            None
        );
    }
    assert_eq!(stream.end_trip().error, None);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.08);
    assert_eq!(stream.process_gnss(rejected).error, None);
    assert_eq!(stream.process_imu(imu(0.09, raw)).error, None);
    assert_eq!(stream.end_trip().error, None);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.09);
}

#[test]
fn empty_end_trip_preserves_the_supplied_joint_prior() {
    let (config, state, prior, _) = fixture(12., 0.1, 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 12.).unwrap();
    for _ in 0..3 {
        assert_eq!(stream.end_trip().error, None);
        assert_eq!(stream.navigation().unwrap().state(), &state);
        assert_eq!(
            stream.navigation().unwrap().covariance().to_covariance(),
            prior.to_covariance()
        );
        assert_eq!(stream.navigation().unwrap().epoch_s(), 12.);
    }
}

#[test]
fn trimming_the_initial_interval_preserves_the_physical_sample_noise_aperture() {
    let (mut config, state, _, raw) = fixture(0.005, 1., 0.);
    let q = 0.004;
    config.filter.noise.imu =
        SpectralDensity::diagonal(Vector::from_array([q, q, q, 0., 0., 0.])).unwrap();
    let prior = Udu::from_diagonal(Vector::from_array([0.; 21])).unwrap();
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.005).unwrap();
    // The boundary sample establishes a 10 ms physical measurement aperture;
    // only its final 5 ms lies after the explicitly supplied prior epoch.
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    assert_eq!(stream.process_imu(imu(0.01, raw)).error, None);
    assert_eq!(stream.end_trip().error, None);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.01);
    let variance = stream.navigation().unwrap().covariance().variances();
    let actual = variance.as_slice()[3..6].iter().sum::<f32>();
    let expected = 3. * q * 0.005_f32.powi(2) / 0.01;
    assert!(
        (actual - expected).abs() < expected * 1e-5,
        "variance={actual}, expected={expected}"
    );
}

#[test]
fn first_imu_cannot_invent_a_long_aperture_after_the_supplied_prior() {
    let (config, state, prior, raw) = fixture(0., 0., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(
        stream.process_imu(imu(1., raw)).error,
        Some(RuntimeError::ImuGap)
    );
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.);
    assert_eq!(stream.navigation().unwrap().state(), &state);
    assert_eq!(
        stream.navigation().unwrap().covariance().to_covariance(),
        prior.to_covariance()
    );
    assert!(!stream.health().navigation_usable);
}

#[test]
fn invalid_packet_does_not_clear_the_missing_imu_reinitialization_requirement() {
    let (config, state, prior, raw) = fixture(0., 0., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    assert_eq!(stream.process_imu(imu(0.01, raw)).error, None);
    assert_eq!(
        stream.process_imu(imu(1., raw)).error,
        Some(RuntimeError::ImuGap)
    );
    assert!(!stream.health().navigation_usable);
    let mut bad = fix(0.03);
    bad.vel_ned_mps[0] = f32::NAN;
    assert_eq!(
        stream.process_gnss(bad).error,
        Some(RuntimeError::InvalidInput)
    );
    assert!(!stream.health().navigation_usable);
    assert_eq!(
        stream.process_imu(imu(0.02, raw)).error,
        Some(RuntimeError::ImuGap)
    );
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.01);
}

#[test]
fn failed_core_aperture_latches_its_cause_and_requires_an_explicit_new_prior() {
    let (config, state, prior, raw) = fixture(0., 0., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    let unrepresentable = ImuInput {
        specific_force: Vector3::from_array([f32::MAX; 3]),
        ..raw
    };
    assert!(unrepresentable.is_finite());
    let failed = stream.process_imu_with_observer(imu(0.01, unrepresentable), |_, _| {
        panic!("failed core interval emitted a completed step");
    });
    let cause = failed.error.expect("finite but unrepresentable aperture");
    assert!(matches!(cause, RuntimeError::Filter(_)));
    assert!(!failed.navigation_usable);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.);
    assert_eq!(stream.navigation().unwrap().state(), &state);
    assert_eq!(
        stream.navigation().unwrap().covariance().to_covariance(),
        prior.to_covariance()
    );

    let mut malformed = fix(0.02);
    malformed.pos_std_m[0] = f32::NAN;
    assert_eq!(
        stream.process_gnss(malformed).error,
        Some(RuntimeError::InvalidInput)
    );
    assert!(!stream.health().navigation_usable);
    // Neither a packet error, a corrected timestamp retry, later data, nor
    // flushing can conceal the first failed physical aperture.
    for update in [
        stream.process_imu(imu(0.01, raw)),
        stream.process_imu(imu(0.02, raw)),
        stream.process_gnss(fix(0.02)),
        stream.end_trip(),
    ] {
        assert_eq!(update.error, Some(cause));
        assert!(!update.navigation_usable);
    }
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.);
    assert_eq!(stream.navigation().unwrap().state(), &state);
    assert_eq!(
        stream.navigation().unwrap().covariance().to_covariance(),
        prior.to_covariance()
    );
    // A caller can reconstruct explicitly from a justified prior and a valid
    // replacement input; the stopped object never silently skips the interval.
    let mut recovered = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(recovered.process_imu(imu(0.01, raw)).error, None);
    assert_eq!(recovered.navigation().unwrap().epoch_s(), 0.01);
    assert!(recovered.health().navigation_usable);
}

#[test]
fn health_uses_reported_car_attitude_with_sensor_mount_cross_covariance() {
    let (mut config, state, _, _) = fixture(0., 0., 0.);
    config.health.attitude_sigma_rad = 0.1;
    let c_ec = state.car_attitude().matrix();
    let mut shared = Factor::<21, 6>::zero();
    for r in 0..3 {
        for c in 0..3 {
            shared[6 + r][c] = 0.5 * c_ec[(r, c)];
            shared[6 + r][3 + c] = 0.01 * c_ec[(r, c)];
        }
        shared[15 + r][r] = 0.5;
    }
    let common_prior = Udu::from_factor_in_place(&mut shared, 6).unwrap();
    let common = SensorFusion::from_prior(config, state, common_prior, 0.).unwrap();
    assert!(
        common_prior.variances().as_slice()[6..9]
            .iter()
            .all(|v| *v > 0.24)
    );
    assert!(common.health().navigation_usable);
    assert!((common.health().metrics.attitude_sigma_max_deg.to_radians() - 0.01).abs() < 2e-6);

    let mut variance = [0.; 21];
    variance[6..9].fill(0.01_f32.powi(2));
    variance[15..18].fill(0.5_f32.powi(2));
    let independent = SensorFusion::from_prior(
        config,
        state,
        Udu::from_diagonal(Vector::from_array(variance)).unwrap(),
        0.,
    )
    .unwrap();
    assert!(!independent.health().navigation_usable);
    for stream in [&common, &independent] {
        let solution = stream.solution().unwrap();
        let expected = (6..9)
            .map(|axis| solution.covariance[(axis, axis)])
            .fold(0., f32::max)
            .sqrt();
        let reported = stream.health().metrics.attitude_sigma_max_deg.to_radians();
        assert!((reported - expected).abs() < 2e-6);
    }
}

#[test]
fn rejected_gnss_position_remains_degraded_when_velocity_and_later_imus_are_accepted() {
    use sensor_fusion::{FUSION_HEALTH_REASON_GNSS_REJECTING, FusionState};

    let (config, state, prior, raw) = fixture(0., 0., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0.01, raw)).error, None);
    let mut inconsistent = fix(0.015);
    inconsistent.lat_deg = 0.001; // About 111 m with a metre-scale position prior.
    assert_eq!(stream.process_gnss(inconsistent).error, None);
    assert_eq!(stream.process_imu(imu(0.02, raw)).error, None);
    let report = stream.diagnostics().unwrap();
    assert!(report.diagnostics.blocks[0].present);
    assert!(!report.diagnostics.blocks[0].accepted);
    assert!(report.diagnostics.blocks[1].accepted);

    for time in [0.02, 0.03, 0.04] {
        if time > 0.02 {
            assert_eq!(stream.process_imu(imu(time, raw)).error, None);
            assert!(!stream.diagnostics().unwrap().diagnostics.blocks[0].present);
        }
        let health = stream.health();
        assert_eq!(health.state, FusionState::Degraded);
        assert!(health.degraded);
        assert!(health.navigation_usable);
        assert_ne!(health.reason_mask & FUSION_HEALTH_REASON_GNSS_REJECTING, 0);
        assert_eq!(health.metrics.recent_gnss_issue_count, 1);
    }

    // A clean receiver result clears the input-health issue without a reset,
    // while the same state and covariance continue through the next aperture.
    assert_eq!(stream.process_gnss(fix(0.045)).error, None);
    assert_eq!(stream.process_imu(imu(0.05, raw)).error, None);
    let report = stream.diagnostics().unwrap();
    assert!(report.diagnostics.blocks[..2].iter().all(|b| b.accepted));
    let health = stream.health();
    assert!(!health.degraded);
    assert!(health.navigation_usable);
    assert_eq!(health.reason_mask & FUSION_HEALTH_REASON_GNSS_REJECTING, 0);
    assert_eq!(health.metrics.recent_gnss_issue_count, 0);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.05);
}

#[test]
fn conflicting_fix_in_one_aperture_is_reported_without_blocking_later_input() {
    let (config, state, prior, raw) = fixture(0., 1., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    assert_eq!(stream.process_gnss(fix(0.015)).error, None);
    assert_eq!(stream.process_gnss(fix(0.018)).error, None);
    for time in [0.01, 0.02, 0.03] {
        assert_eq!(stream.process_imu(imu(time, raw)).error, None);
    }
    assert_eq!(
        stream.end_trip().error,
        Some(RuntimeError::MultipleFixesInAperture)
    );
    assert_eq!(stream.end_trip().error, None);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.03);
    assert_eq!(stream.process_gnss(fix(0.04)).error, None);
    assert_eq!(stream.process_imu(imu(0.04, raw)).error, None);
    assert_eq!(stream.end_trip().error, None);
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.04);
}

fn local_bootstrap(tilt: f32, height: f32, gyro_intensity: f32) -> (SensorFusion, ImuInput) {
    local_bootstrap_with_velocity(tilt, height, gyro_intensity, VelocityMode::ThreeDimensional)
}

fn local_bootstrap_with_velocity(
    tilt: f32,
    height: f32,
    gyro_intensity: f32,
    velocity_mode: VelocityMode,
) -> (SensorFusion, ImuInput) {
    let (mut config, mut truth, _, _) = fixture(0., 1., 0.02);
    config.initialization.gravity_duration_s = 0.025;
    config.initialization.gravity_residual_std_mps2 = 0.02;
    config.initialization.heading_prior_rad = None;
    config.initialization.delay_s = 0.02;
    config.initialization.antenna_height_m = height;
    config.initialization.prior_std.as_mut_slice()[6..9].fill(0.01);
    config.initialization.prior_std.as_mut_slice()[9..12].fill(0.001);
    config.initialization.prior_std.as_mut_slice()[15..18].fill(0.15);
    config.initialization.prior_std[18] = 0.;
    config.filter.noise.imu = SpectralDensity::diagonal(Vector::from_array([
        1e-5,
        1e-5,
        1e-5,
        gyro_intensity,
        gyro_intensity,
        gyro_intensity,
    ]))
    .unwrap();
    truth.q_cs = Rotation::new([(tilt / 2.).cos(), (tilt / 2.).sin(), 0., 0.]).unwrap();
    truth.q_es = geodetic::ned_to_ecef(0., 0.)
        .unwrap()
        .compose(&Rotation::<Ned, Car>::identity())
        .compose(&truth.q_cs);
    let input = ImuInput {
        specific_force: truth
            .q_es
            .inverse()
            .rotate(-prediction::gravity(truth.x_e).0),
        angular_rate: truth.q_es.inverse().rotate(geodetic::EARTH_RATE),
    };
    let mut stream = SensorFusion::with_config(config).unwrap();
    let mut initial_fix = fix(f64::from(config.initialization.delay_s));
    initial_fix.height_m = f64::from(height);
    initial_fix.heading_rad = Some(0.);
    initial_fix.velocity_mode = velocity_mode;
    if velocity_mode == VelocityMode::Horizontal {
        initial_fix.vel_ned_mps[2] = f32::NAN;
        initial_fix.vel_std_mps[2] = f32::NAN;
    }
    assert_eq!(stream.process_gnss(initial_fix).error, None);
    for time in [0., 0.01, 0.02, 0.03, 0.04, 0.05, 0.06] {
        assert_eq!(stream.process_imu(imu(time, input)).error, None);
    }
    assert!(stream.navigation().is_none());
    let update = stream.process_gnss(GnssSample {
        t_s: 0.05 + f64::from(config.initialization.delay_s),
        ..initial_fix
    });
    assert_eq!(update.error, None);
    assert!(update.navigation_started);
    assert!((stream.navigation().unwrap().epoch_s() - 0.05).abs() < 1e-15);
    (stream, input)
}

#[test]
fn stationary_bootstrap_honors_manual_considered_calibration_means_and_uncertainty() {
    let (mut config, mut truth, _, _) = fixture(0., 1., 0.);
    config.initialization.mount_mode =
        sensor_fusion::MountMode::Manual(Rotation::new([1., 0., 0., 0.]).unwrap());
    config.initialization.gravity_duration_s = 0.025;
    config.initialization.gravity_residual_std_mps2 = 0.02;
    config.initialization.heading_prior_rad = Some(0.);
    config.initialization.prior_std.as_mut_slice()[6..9].fill(0.01);
    config.initialization.prior_std.as_mut_slice()[15..18].fill(0.15);
    config.filter.calibration.mounting = false;
    config.filter.calibration.accelerometer_correction = false;
    let tilt = 0.08_f32;
    truth.q_cs = Rotation::new([(tilt / 2.).cos(), (tilt / 2.).sin(), 0., 0.]).unwrap();
    truth.q_es = geodetic::ned_to_ecef(0., 0.)
        .unwrap()
        .compose(&Rotation::<Ned, Car>::identity())
        .compose(&truth.q_cs);
    let input = ImuInput {
        specific_force: truth
            .q_es
            .inverse()
            .rotate(-prediction::gravity(truth.x_e).0),
        angular_rate: truth.q_es.inverse().rotate(geodetic::EARTH_RATE),
    };
    let mut stream = SensorFusion::with_config(config).unwrap();
    assert_eq!(stream.process_gnss(fix(0.)).error, None);
    for time in [0., 0.01, 0.02, 0.03, 0.04, 0.05, 0.06] {
        assert_eq!(stream.process_imu(imu(time, input)).error, None);
    }
    let update = stream.process_gnss(fix(0.05));
    assert_eq!(update.error, None);
    assert!(update.navigation_started);
    let initialized = stream.navigation().unwrap();
    assert_eq!(
        initialized.state().q_cs,
        Rotation::<Car, Sensor>::identity()
    );
    assert_eq!(initialized.state().b_f.into_array(), [0.; 3]);
    let covariance = initialized.covariance().to_covariance();
    for axis in (9..12).chain(15..18) {
        let expected = config.initialization.prior_std[axis].powi(2);
        assert!((covariance[(axis, axis)] - expected).abs() < expected * 2e-5);
    }
    // Holding these means does not delete their observation sensitivity or
    // treat their uncertainty as zero. The induced cross-block remains.
    assert!((6..9).any(|row| (15..18).any(|column| covariance[(row, column)].abs() > 1e-7)));
}

#[test]
fn delayed_heading_selects_a_recent_disjoint_gravity_window_after_history_wraps() {
    let (mut config, truth, _, _) = fixture(0., 1., 0.);
    let sample_period = 0.01;
    let duration = 20.;
    let rate = 0.01_f32;
    config.initialization.delay_s = 0.2;
    config.initialization.heading_prior_rad = None;
    config.initialization.gravity_duration_s = 0.025;
    config.initialization.gravity_residual_std_mps2 = 0.02;
    config.initialization.prior_std.as_mut_slice()[6..9].fill(0.001);
    config.initialization.prior_std.as_mut_slice()[9..12].fill(0.001);
    config.filter.noise.imu = SpectralDensity::diagonal(Vector::from_array([
        1e-6, 1e-6, 1e-6, 2.5e-5, 2.5e-5, 2.5e-5,
    ]))
    .unwrap();
    let q_en = geodetic::ned_to_ecef(0., 0.).unwrap();
    let mut stream = SensorFusion::with_config(config).unwrap();
    assert_eq!(stream.process_gnss(fix(0.)).error, None);
    for step in 0..=2000 {
        let time = f64::from(step) * sample_period;
        let roll = rate * time as f32;
        let q_ns =
            Rotation::<Ned, Sensor>::new([(roll / 2.).cos(), (roll / 2.).sin(), 0., 0.]).unwrap();
        let q_es = q_en.compose(&q_ns);
        let mut angular_rate = q_es.inverse().rotate(geodetic::EARTH_RATE);
        angular_rate[0] += rate;
        let input = ImuInput {
            specific_force: q_es.inverse().rotate(-prediction::gravity(truth.x_e).0),
            angular_rate,
        };
        assert_eq!(stream.process_imu(imu(time, input)).error, None);
        if step > 0 && step % 10 == 0 {
            // The receiver timestamp is 0.2s later than physical acquisition.
            // Its arrival here also trails that acquisition by 0.2s, requiring
            // a window older than several newly completed 25ms windows.
            let mut sample = fix(time);
            if step == 2000 {
                sample.heading_rad = Some(0.);
            }
            assert_eq!(stream.process_gnss(sample).error, None);
        }
        if step < 2000 {
            assert!(stream.navigation().is_none());
        }
    }
    let filter = stream.navigation().expect("delayed heading can initialize");
    let expected_epoch = duration - f64::from(config.initialization.delay_s);
    assert_eq!(filter.epoch_s(), expected_epoch);
    let true_roll = rate * expected_epoch as f32;
    let c_ns = q_en.inverse().compose(&filter.state().q_es).matrix();
    let estimated_roll = c_ns[(2, 1)].atan2(c_ns[(2, 2)]);
    // A fresh completed window can lag by at most two window spans including
    // aperture rounding. The one-step local gravity correction has the usual
    // |theta-sin(theta)| <= |theta|^3/6 remainder. The declared force-noise and
    // nuisance-bias levels contribute less than 1e-4 rad here.
    let temporal_lag =
        2. * rate * (config.initialization.gravity_duration_s + sample_period as f32);
    let local_remainder = true_roll.powi(3) / 6.;
    let bound = temporal_lag + local_remainder + 1e-4;
    assert!(
        (estimated_roll - true_roll).abs() < bound,
        "sensor roll={estimated_roll}, current truth={true_roll}, bound={bound}"
    );
}

#[test]
fn detected_motion_clears_completed_and_partial_startup_windows() {
    let (mut config, mut truth, _, raw) = fixture(0., 1., 0.);
    config.initialization.heading_prior_rad = None;
    config.initialization.gravity_duration_s = 0.025;
    config.initialization.prior_std.as_mut_slice()[6..9].fill(0.001);
    config.initialization.prior_std.as_mut_slice()[9..12].fill(0.001);
    let mut stream = SensorFusion::with_config(config).unwrap();
    assert_eq!(stream.process_gnss(fix(0.)).error, None);
    for time in [0., 0.01, 0.02, 0.03, 0.04] {
        assert_eq!(stream.process_imu(imu(time, raw)).error, None);
    }
    let motion = ImuInput {
        angular_rate: Vector3::from_array([0.2, 0., 0.]),
        ..raw
    };
    assert_eq!(stream.process_imu(imu(0.05, motion)).error, None);
    truth.q_cs = Rotation::new([(0.08_f32 / 2.).cos(), (0.08_f32 / 2.).sin(), 0., 0.]).unwrap();
    truth.q_es = geodetic::ned_to_ecef(0., 0.)
        .unwrap()
        .compose(&Rotation::<Ned, Car>::identity())
        .compose(&truth.q_cs);
    let tilted = ImuInput {
        specific_force: truth
            .q_es
            .inverse()
            .rotate(-prediction::gravity(truth.x_e).0),
        angular_rate: truth.q_es.inverse().rotate(geodetic::EARTH_RATE),
    };
    for time in [0.06, 0.07] {
        assert_eq!(stream.process_imu(imu(time, tilted)).error, None);
    }
    let mut sample = fix(0.07);
    sample.heading_rad = Some(0.);
    assert_eq!(stream.process_gnss(sample).error, None);
    assert!(
        stream.navigation().is_none(),
        "old gravity history was invalidated"
    );
    for time in [0.08, 0.09] {
        assert_eq!(stream.process_imu(imu(time, tilted)).error, None);
    }
    sample.t_s = 0.09;
    assert_eq!(stream.process_gnss(sample).error, None);
    let state = stream.navigation().expect("new qualified window").state();
    let c_ns = geodetic::ned_to_ecef(0., 0.)
        .unwrap()
        .inverse()
        .compose(&state.q_es)
        .matrix();
    assert!((c_ns[(2, 1)].atan2(c_ns[(2, 2)]) - 0.08).abs() < 0.003);
}

#[test]
fn accepted_motion_fix_invalidates_gravity_but_a_rejected_packet_does_not() {
    for accepted_motion in [false, true] {
        let (mut config, _, _, raw) = fixture(0., 1., 0.);
        config.initialization.heading_prior_rad = None;
        config.initialization.gravity_duration_s = 0.025;
        let mut stream = SensorFusion::with_config(config).unwrap();
        assert_eq!(stream.process_gnss(fix(0.)).error, None);
        for time in [0., 0.01, 0.02, 0.03, 0.04, 0.05] {
            assert_eq!(stream.process_imu(imu(time, raw)).error, None);
        }
        let mut motion = fix(0.051);
        motion.vel_ned_mps[0] = 1.;
        if !accepted_motion {
            motion.pos_std_m[0] = f32::NAN;
        }
        assert_eq!(
            stream.process_gnss(motion).error,
            (!accepted_motion).then_some(RuntimeError::InvalidInput)
        );
        // No IMU packet intervenes. A subsequent stopped fix cannot revive a
        // window invalidated by accepted motion; a rejected packet contributes
        // no evidence and leaves the previous qualification intact.
        let mut stopped = fix(0.052);
        stopped.heading_rad = Some(0.);
        let update = stream.process_gnss(stopped);
        assert_eq!(update.error, None);
        assert_eq!(update.navigation_started, !accepted_motion);
    }
}

#[test]
fn refreshed_gravity_uses_the_selected_windows_actual_mean_variance() {
    let (mut config, state, _, raw) = fixture(0., 1., 0.);
    let q_force = 1e-4;
    config.initialization.gravity_duration_s = 0.025;
    config.initialization.gravity_residual_std_mps2 = 0.;
    config.initialization.heading_prior_rad = None;
    config.initialization.prior_std.as_mut_slice().fill(0.);
    config.initialization.prior_std.as_mut_slice()[15..17].fill(0.2);
    config.filter.noise.imu =
        SpectralDensity::diagonal(Vector::from_array([q_force, q_force, q_force, 0., 0., 0.]))
            .unwrap();
    let mut stream = SensorFusion::with_config(config).unwrap();
    assert_eq!(stream.process_gnss(fix(0.)).error, None);
    for step in 0..=9 {
        assert_eq!(
            stream.process_imu(imu(f64::from(step) * 0.01, raw)).error,
            None
        );
    }
    // Completed windows end at .03, .06, .09. The delayed physical epoch .05
    // requires the first window and an independent .04-.05 gyro aperture.
    // Its actual duration is .03, not the requested .025 or current accumulator.
    let mut sample = fix(0.05);
    sample.heading_rad = Some(0.);
    assert_eq!(stream.process_gnss(sample).error, None);
    let filter = stream
        .navigation()
        .expect("supported historical gravity window");
    assert_eq!(filter.epoch_s(), 0.05);
    let gravity_squared = prediction::gravity(state.x_e)
        .0
        .as_vector()
        .iter()
        .map(|g| g * g)
        .sum::<f32>();
    let expected = 1. / (1. / 0.2_f32.powi(2) + gravity_squared / (q_force / 0.03));
    for variance in &filter.covariance().variances().as_slice()[15..17] {
        assert!(
            (variance - expected).abs() < expected * 3e-5 + 1e-9,
            "variance={variance}, expected={expected}"
        );
    }
}

#[test]
fn gravity_is_a_once_only_mount_prior_with_exact_delayed_start_epoch() {
    let (mut stream, _) = local_bootstrap(0.08, 1.5, 1e-5);
    let mount = stream.mount_q_cs().unwrap().quaternion().into_array();
    let tilt = 2. * mount[1].atan2(mount[0]);
    assert!((tilt - 0.08).abs() < 0.003, "gravity-derived tilt {tilt}");
    let position = stream.navigation().unwrap().state().x_e;
    assert!(
        (position[0] - 6_378_137.).abs() < 0.01,
        "IMU origin {position:?}"
    );
    // This accelerometer history is deliberately no longer stationary. With no
    // further observations, propagation must not reuse the initial gravity
    // likelihood to refine mounting tilt.
    let dynamic = ImuInput {
        specific_force: Vector3::from_array([2., -1., -9.4]),
        angular_rate: Vector3::from_array([0.01, 0.02, 0.2]),
    };
    for step in 7..=20 {
        assert_eq!(
            stream
                .process_imu_with_constraints(
                    imu(f64::from(step) * 0.01, dynamic),
                    ConstraintValidity::default()
                )
                .error,
            None
        );
    }
    assert_eq!(stream.end_trip().error, None);
    for (before, after) in mount
        .iter()
        .zip(stream.mount_q_cs().unwrap().quaternion().into_array())
    {
        assert!((before - after).abs() < 3e-7);
    }
    assert_eq!(stream.navigation().unwrap().epoch_s(), 0.2);
}

#[test]
fn bootstrap_lever_velocity_retains_independent_pre_epoch_gyro_uncertainty() {
    let height = 1.5;
    let q_gyro = 1e-4;
    let (quiet, _) = local_bootstrap(0., height, 0.);
    let (noisy, _) = local_bootstrap(0., height, q_gyro);
    let quiet_variance = quiet.navigation().unwrap().covariance().variances();
    let noisy_variance = noisy.navigation().unwrap().covariance().variances();
    // At lat/lon zero, the antenna lever is radial (ECEF +X), so the two
    // transverse velocity variances receive h² Q_gyro / physical aperture.
    let expected = height * height * q_gyro / 0.01;
    for axis in [4, 5] {
        let increase = noisy_variance[axis] - quiet_variance[axis];
        assert!(
            (increase - expected).abs() < expected * 2e-4,
            "velocity axis {axis}: increase={increase}, expected={expected}"
        );
    }
    assert!((noisy_variance[3] - quiet_variance[3]).abs() < 1e-6);
}

#[test]
fn horizontal_bootstrap_retains_the_unobserved_vertical_velocity_prior() {
    let (complete, _) = local_bootstrap(0., 0., 0.);
    let (horizontal, _) = local_bootstrap_with_velocity(0., 0., 0., VelocityMode::Horizontal);
    let complete_variance = complete.navigation().unwrap().covariance().variances();
    let horizontal_variance = horizontal.navigation().unwrap().covariance().variances();
    // The configured initial NED velocity prior is 1 m²/s² per axis. At the
    // equator/prime meridian, ECEF X is vertical and must retain that prior.
    assert!((horizontal_variance[3] - 1.).abs() < 1e-6);
    assert!((complete_variance[3] - 0.04).abs() < 1e-6);
    for axis in [4, 5] {
        assert!((horizontal_variance[axis] - complete_variance[axis]).abs() < 1e-6);
    }
}

#[test]
fn unavailable_velocity_uses_only_known_raw_speed_for_stationary_qualification() {
    let (mut config, _, _, raw) = fixture(0., 1., 0.);
    config.initialization.gravity_duration_s = 0.015;
    config.initialization.heading_prior_rad = Some(0.);
    // Unavailable means no velocity likelihood. A finite raw speed may still
    // be supplied as a stationarity hint without a characterized covariance;
    // an unknown raw speed is NaN, never a synthetic stopped measurement.
    for (raw_speed, can_start) in [
        ([0.; 3], true),
        ([2., 0., f32::NAN], false),
        ([f32::NAN; 3], false),
    ] {
        let mut stream = SensorFusion::with_config(config).unwrap();
        let mut sample = fix(0.);
        sample.velocity_mode = VelocityMode::Unavailable;
        sample.vel_ned_mps = Vector3::from_array(raw_speed);
        sample.vel_std_mps = Vector::from_array([f32::NAN; 3]);
        assert_eq!(stream.process_gnss(sample).error, None);
        for time in [0., 0.01, 0.02, 0.03, 0.04, 0.05] {
            assert_eq!(stream.process_imu(imu(time, raw)).error, None);
        }
        sample.t_s = 0.04;
        let update = stream.process_gnss(sample);
        assert_eq!(update.error, None);
        assert_eq!(update.navigation_started, can_start);
        assert_eq!(stream.navigation().is_some(), can_start);
    }
}

fn one_fix(sample: GnssSample) -> SensorFusion {
    let (config, state, prior, raw) = fixture(0., 0., 0.);
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    assert_eq!(stream.process_gnss(sample).error, None);
    assert_eq!(stream.process_imu(imu(0.01, raw)).error, None);
    stream
}

#[test]
fn horizontal_velocity_has_two_rows_and_never_observes_missing_down_velocity() {
    let mut horizontal = fix(0.01);
    horizontal.velocity_mode = VelocityMode::Horizontal;
    let ordinary = one_fix(horizontal);
    horizontal.vel_ned_mps[2] = f32::NAN;
    horizontal.vel_std_mps[2] = f32::NAN;
    let missing = one_fix(horizontal);
    assert_eq!(
        ordinary.navigation().unwrap().state(),
        missing.navigation().unwrap().state()
    );
    assert_eq!(
        ordinary.navigation().unwrap().covariance().to_covariance(),
        missing.navigation().unwrap().covariance().to_covariance()
    );
    let diagnostic = missing.diagnostics().unwrap().diagnostics;
    assert_eq!(diagnostic.accepted_rows, 5);
    assert_eq!(diagnostic.blocks[1].dimension, 2);
    assert!(diagnostic.blocks[1].accepted);
    let covariance = missing.navigation().unwrap().covariance().variances();
    // At the equator/prime meridian, ECEF X is vertical; Y/Z span horizontal.
    assert!(covariance[3] > 0.099);
    assert!(covariance[4] < 0.03 && covariance[5] < 0.03);
}

#[test]
fn unavailable_velocity_is_position_only_even_with_nonfinite_unused_components() {
    let mut sample = fix(0.01);
    sample.velocity_mode = VelocityMode::Unavailable;
    let ordinary = one_fix(sample);
    sample.vel_ned_mps = Vector3::from_array([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    sample.vel_std_mps = Vector::from_array([f32::NAN; 3]);
    let missing = one_fix(sample);
    assert_eq!(
        ordinary.navigation().unwrap().state(),
        missing.navigation().unwrap().state()
    );
    assert_eq!(
        ordinary.navigation().unwrap().covariance().to_covariance(),
        missing.navigation().unwrap().covariance().to_covariance()
    );
    let diagnostic = missing.diagnostics().unwrap().diagnostics;
    assert_eq!(diagnostic.accepted_rows, 3);
    assert!(!diagnostic.blocks[1].present);
    assert!(
        missing
            .navigation()
            .unwrap()
            .covariance()
            .variances()
            .as_slice()[3..6]
            .iter()
            .all(|v| *v > 0.099)
    );
}

#[test]
fn horizontal_rank_two_correlated_covariance_is_supported_away_from_axis_alignment() {
    let (config, mut state, prior, _) = fixture(0., 0., 0.);
    let latitude = 43.64_f64;
    let longitude = -79.3_f64;
    state.x_e =
        geodetic::geodetic_to_ecef(latitude.to_radians(), longitude.to_radians(), 0.).unwrap();
    state.q_es = geodetic::ned_to_ecef(latitude.to_radians(), longitude.to_radians())
        .unwrap()
        .compose(&Rotation::<Ned, Sensor>::identity());
    let raw = ImuInput {
        specific_force: state
            .q_es
            .inverse()
            .rotate(-prediction::gravity(state.x_e).0),
        angular_rate: state.q_es.inverse().rotate(geodetic::EARTH_RATE),
    };
    let mut sample = fix(0.01);
    sample.lat_deg = latitude;
    sample.lon_deg = longitude;
    sample.velocity_mode = VelocityMode::Horizontal;
    sample.velocity_covariance_ned = Some(Matrix::from_rows([
        [0.04, 0.015, 0.],
        [0.015, 0.09, 0.],
        [0., 0., 0.],
    ]));
    let mut stream = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(stream.process_imu(imu(0., raw)).error, None);
    assert_eq!(stream.process_gnss(sample).error, None);
    assert_eq!(stream.process_imu(imu(0.01, raw)).error, None);
    assert_eq!(stream.diagnostics().unwrap().diagnostics.accepted_rows, 5);
    assert!(
        stream
            .navigation()
            .unwrap()
            .covariance()
            .variances()
            .iter()
            .all(|x| x.is_finite() && *x >= 0.)
    );
    // Down is absent, including its variance and cross-covariances. Only the
    // selected horizontal covariance block is part of this likelihood.
    sample.velocity_covariance_ned = Some(Matrix::from_rows([
        [0.04, 0.015, f32::NAN],
        [0.015, 0.09, f32::NAN],
        [f32::NAN; 3],
    ]));
    let mut missing_down = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
    assert_eq!(missing_down.process_imu(imu(0., raw)).error, None);
    assert_eq!(missing_down.process_gnss(sample).error, None);
    assert_eq!(missing_down.process_imu(imu(0.01, raw)).error, None);
    assert_eq!(
        missing_down.navigation().unwrap().state(),
        stream.navigation().unwrap().state()
    );
    assert_eq!(
        missing_down
            .navigation()
            .unwrap()
            .covariance()
            .to_covariance(),
        stream.navigation().unwrap().covariance().to_covariance()
    );
}

#[test]
fn horizontal_velocity_gate_uses_two_degrees_of_freedom() {
    let (config, state, prior, raw) = fixture(0., 0., 0.);
    let mut predicted = NavigationFilter::new(config.filter, state, prior, 0.).unwrap();
    predicted
        .step(
            ImuInterval {
                start_s: 0.,
                end_s: 0.01,
                input: raw,
            },
            Observations::default(),
        )
        .unwrap();
    let q_ne = geodetic::ned_to_ecef(0., 0.).unwrap().inverse();
    let c_ne = q_ne.matrix();
    let north = core::array::from_fn::<_, 3, _>(|c| c_ne[(0, c)]);
    let covariance = predicted.covariance().to_covariance();
    let north_variance: f32 = (0..3)
        .map(|r| {
            (0..3)
                .map(|c| north[r] * covariance[(3 + r, 3 + c)] * north[c])
                .sum::<f32>()
        })
        .sum();
    let mut sample = fix(0.01);
    sample.velocity_mode = VelocityMode::Horizontal;
    // NIS=15 exceeds chi-square(2, .999)=13.8155, while the 3D threshold
    // 16.2662 would incorrectly admit it under the stated false-alarm level.
    sample.vel_ned_mps[0] = (15. * (north_variance + sample.vel_std_mps[0].powi(2))).sqrt();
    let stream = one_fix(sample);
    let velocity = stream.diagnostics().unwrap().diagnostics.blocks[1];
    assert_eq!(velocity.dimension, 2);
    assert!((velocity.normalized_innovation_squared - 15.).abs() < 0.01);
    assert!(!velocity.accepted);
    assert!(stream.diagnostics().unwrap().diagnostics.blocks[0].accepted);
}

/// Independent analytic trajectory: stationary for three seconds, then constant
/// ECEF acceleration along the car's forward axis. The sensor can be upside
/// down with arbitrary mounting yaw. Neither truth rotation is an input prior.
fn straight_alignment_sample(
    time: f64,
    accelerate: bool,
    heading: f32,
    mount: Rotation<Car, Sensor>,
) -> (ImuSample, GnssSample, Rotation<Ecef, Sensor>) {
    let start =
        geodetic::geodetic_to_ecef(43_f64.to_radians(), -79_f64.to_radians(), 150.).unwrap();
    let q_en = geodetic::ned_to_ecef(43_f64.to_radians(), -79_f64.to_radians()).unwrap();
    let q_nc =
        Rotation::<Ned, Car>::new([(heading / 2.).cos(), 0., 0., (heading / 2.).sin()]).unwrap();
    let q_ec = q_en.compose(&q_nc);
    let q_es = q_ec.compose(&mount);
    let forward = q_ec.rotate(Vector3::new(1., 0., 0.)).into_array();
    let moving = if accelerate { (time - 3.).max(0.) } else { 0. };
    let position = geodetic::Position::<Ecef>::from_array(core::array::from_fn(|i| {
        start[i] + f64::from(forward[i]) * moving * moving
    }));
    let velocity = forward.map(|x| x * (2. * moving) as f32);
    let lla = geodetic::ecef_to_geodetic(position).unwrap();
    let q_ne = geodetic::ned_to_ecef(lla[0], lla[1]).unwrap().inverse();
    let receiver = GnssSample {
        t_s: time,
        lat_deg: lla[0].to_degrees(),
        lon_deg: lla[1].to_degrees(),
        height_m: lla[2],
        vel_ned_mps: q_ne.rotate(Vector3::from_array(velocity)),
        pos_std_m: Vector::from_array([1., 1., 2.]),
        vel_std_mps: Vector::from_array([0.05; 3]),
        heading_rad: None,
        ..fix(time)
    };
    // The IMU sample is the aperture mean. Midpoint kinematics are exact for
    // this constant acceleration; gravity curvature is negligible over 25 m.
    let midpoint = if accelerate {
        (time - 0.005 - 3.).max(0.)
    } else {
        0.
    };
    let midpoint_position =
        core::array::from_fn(|i| start[i] + f64::from(forward[i]) * midpoint * midpoint);
    let midpoint_velocity = forward.map(|x| x * (2. * midpoint) as f32);
    let acceleration = if accelerate && time > 3. {
        forward.map(|x| 2. * x)
    } else {
        [0.; 3]
    };
    let gravity = prediction::gravity(geodetic::Position::from_array(midpoint_position)).0;
    let [wx, wy, wz] = geodetic::EARTH_RATE.into_array();
    let [vx, vy, vz] = midpoint_velocity;
    let coriolis = [wy * vz - wz * vy, wz * vx - wx * vz, wx * vy - wy * vx];
    let specific_force_e =
        core::array::from_fn(|i| acceleration[i] - gravity[i] + 2. * coriolis[i]);
    let gyro_bias = [0.001, -0.002, 0.0015];
    let earth_s = q_es.inverse().rotate(geodetic::EARTH_RATE);
    let raw = ImuSample {
        t_s: time,
        accel_mps2: q_es.inverse().rotate(Vector3::from_array(specific_force_e)),
        gyro_radps: Vector3::from_array(core::array::from_fn(|i| earth_s[i] + gyro_bias[i])),
    };
    (raw, receiver, q_es)
}

fn upside_down_mount() -> Rotation<Car, Sensor> {
    let yaw = Rotation::<Car, Car>::new([0.9_f32.cos(), 0., 0., 0.9_f32.sin()]).unwrap();
    let pitch = Rotation::<Car, Car>::new([0.085_f32.cos(), 0., -0.085_f32.sin(), 0.]).unwrap();
    let roll = Rotation::<Car, Sensor>::new([1.475_f32.cos(), 1.475_f32.sin(), 0., 0.]).unwrap();
    yaw.compose(&pitch).compose(&roll)
}

fn quaternion_distance_rad(a: [f32; 4], b: [f32; 4]) -> f64 {
    let dot = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(y))
        .sum::<f64>();
    let na = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    2. * (dot.abs() / (na * nb)).clamp(0., 1.).acos()
}

#[test]
fn automatic_alignment_does_not_invent_heading_from_stationary_gravity() {
    let mut stream = SensorFusion::with_config(Config::default()).unwrap();
    for step in 0..=800 {
        let time = f64::from(step) * 0.01;
        let (raw, receiver, _) = straight_alignment_sample(time, false, 1.2, upside_down_mount());
        assert_eq!(stream.process_imu(raw).error, None);
        if step % 50 == 0 {
            assert_eq!(stream.process_gnss(receiver).error, None);
        }
        assert!(
            stream.navigation().is_none(),
            "gravity at rest cannot identify yaw"
        );
    }
}

#[test]
fn automatic_alignment_uses_gravity_then_velocity_change_for_global_sensor_yaw() {
    for heading in [-2.1, 0.7, 2.8] {
        let mount = upside_down_mount();
        let mut stream = SensorFusion::with_config(Config::default()).unwrap();
        let mut started = false;
        for step in 0..=800 {
            let time = f64::from(step) * 0.01;
            let (raw, receiver, truth_q_es) = straight_alignment_sample(time, true, heading, mount);
            assert_eq!(stream.process_imu(raw).error, None);
            if step % 50 != 0 {
                continue;
            }
            assert_eq!(stream.process_gnss(receiver).error, None);
            let Some(filter) = stream.navigation() else {
                continue;
            };
            assert!(
                time > 3. && time <= 8.,
                "alignment requires moving excitation after gravity"
            );
            // Straight acceleration starts the filter with gravity tilt, before
            // any gyro-turn tilt convergence or coarse completion.
            assert!(!stream.alignment_readiness().tilt_ready);
            assert!(!stream.mount_ready());
            let state = filter.state();
            let sensor_error = quaternion_distance_rad(
                state.q_es.quaternion().into_array(),
                truth_q_es.quaternion().into_array(),
            );
            let mount_error = quaternion_distance_rad(
                state.q_cs.quaternion().into_array(),
                mount.quaternion().into_array(),
            );
            assert!(
                sensor_error < 0.002,
                "heading={heading}, sensor angle error={sensor_error}"
            );
            assert!(
                mount_error < 0.002,
                "heading={heading}, mounting angle error={mount_error}"
            );
            assert!(state.b_f.as_vector().iter().all(|x| x.abs() < 0.01));
            for (actual, bias) in state
                .b_omega
                .as_vector()
                .iter()
                .zip([0.001, -0.002, 0.0015])
            {
                assert!(
                    (actual + bias).abs() < 2e-5,
                    "quiet gyro bias and Earth rate must be separated"
                );
            }
            let covariance = filter.covariance().to_covariance();
            assert!(
                (6..9).any(|row| (15..18).any(|column| covariance[(row, column)].abs() > 1e-5)),
                "sensor and mounting attitude share the same alignment information"
            );
            // Car heading is atan2(v_E,v_N), using the same receiver velocity as
            // the navigation prior. Its analytic covariance with that velocity
            // must survive the sensor/mount coordinate conversion.
            let solution = stream.solution().unwrap();
            let [vn, ve, _] = solution.velocity_n.into_array();
            let speed_squared = vn * vn + ve * ve;
            let expected = [-ve, vn].map(|v| 0.05_f32.powi(2) * v / speed_squared);
            for (axis, expected) in expected.into_iter().enumerate() {
                let actual = solution.covariance[(3 + axis, 8)];
                assert!(
                    (actual - expected).abs() < 2e-5,
                    "velocity/heading cross covariance axis={axis}: actual={actual}, expected={expected}"
                );
            }
            started = true;
            break;
        }
        assert!(
            started,
            "forward acceleration must resolve sensor yaw within five seconds"
        );
    }
}

fn independent_unit_noise(seed: &mut u64) -> f32 {
    // Sum of twelve independent uniforms: deterministic, zero mean, unit variance.
    (0..12)
        .map(|_| {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((*seed >> 32) as u32 as f64 + 0.5) / 4_294_967_296.0) as f32
        })
        .sum::<f32>()
        - 6.
}

#[test]
fn gyro_turn_requires_observable_sustained_rotation_before_conditioning_mount_tilt() {
    let dt = 0.01_f64;
    let (mut config, truth, _, _) = fixture(0., 0., 0.);
    config.constraints.gyro_turn = true;
    config.constraints.rear_axle = false;
    // Exercise a sensor whose single-sample noise exceeds the turn-rate floor,
    // independently of the illustrative runtime profile's future tuning.
    let mut intensity = config.filter.noise.imu.intensity();
    for axis in 3..6 {
        intensity[(axis, axis)] = 2.5e-5;
    }
    config.filter.noise.imu = SpectralDensity::correlated(intensity).unwrap();
    let mut diagonal = [1e-6; 21];
    diagonal[15..18].fill(0.05_f32.powi(2));
    diagonal[18..21].fill(0.);
    let prior = Udu::from_diagonal(Vector::from_array(diagonal)).unwrap();
    let mut stream = SensorFusion::from_prior(config, truth, prior, 0.).unwrap();
    let q_en = geodetic::ned_to_ecef(0., 0.).unwrap();
    let mut seed = 0x3dd9_7b2a_840f_681c;
    let noise_std = (config.filter.noise.imu.intensity()[(3, 3)] / dt as f32).sqrt();
    let mut quiet_rows = 0;
    let mut turning_rows = 0;
    let mut quiet_variance = [0.; 3];
    for step in 0..=1500 {
        let time = f64::from(step) * dt;
        let yaw = 0.15 * (time - 10.).max(0.) as f32;
        let q_es = q_en.compose(
            &Rotation::<Ned, Sensor>::new([(yaw / 2.).cos(), 0., 0., (yaw / 2.).sin()]).unwrap(),
        );
        let mut gyro = q_es.inverse().rotate(geodetic::EARTH_RATE).into_array();
        if time > 10. {
            gyro[2] += 0.15;
        }
        for axis in &mut gyro {
            *axis += noise_std * independent_unit_noise(&mut seed);
        }
        let raw = ImuSample {
            t_s: time,
            gyro_radps: Vector3::from_array(gyro),
            accel_mps2: q_es.inverse().rotate(-prediction::gravity(truth.x_e).0),
        };
        assert_eq!(stream.process_imu(raw).error, None);
        if let Some(report) = stream.diagnostics() {
            if time <= 10. {
                quiet_rows += usize::from(report.diagnostics.blocks[3].present);
            } else {
                turning_rows += usize::from(report.diagnostics.blocks[3].accepted);
            }
        }
        if step == 1000 {
            quiet_variance.copy_from_slice(
                &stream
                    .navigation()
                    .unwrap()
                    .covariance()
                    .variances()
                    .as_slice()[15..18],
            );
        }
    }
    assert_eq!(
        quiet_rows, 0,
        "instantaneous gyro noise does not establish a planar turn"
    );
    for (initial, after) in diagonal[15..18].iter().zip(quiet_variance) {
        assert!(
            (after - initial).abs() < 1e-7,
            "stationary noise cannot calibrate mounting tilt"
        );
    }
    assert!(
        turning_rows > 200,
        "sustained physical rotation should admit the gyro-turn observation"
    );
    let final_variance = stream.navigation().unwrap().covariance().variances();
    for axis in 0..2 {
        assert!(
            final_variance[15 + axis] < 0.8 * quiet_variance[axis],
            "a supported turn supplies mounting tilt information"
        );
    }
}
