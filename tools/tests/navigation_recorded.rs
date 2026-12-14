//! Recorded-data checks for default startup and controlled local convergence.
//!
//! The local-prior experiment deliberately uses the mature recorded reference, then
//! receives the SAME +5 degree car-roll perturbation in every recording. Early
//! reference mount rows contain zero seeds and partially converged estimates;
//! they cannot supply a known local installation prior. Only the initial pose
//! and installation use reference data. Subsequent likelihoods use raw IMU/GNSS.
//! The supplied reference estimates are not independent field ground truth.

use std::fs::File;
use std::io::Read;
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};
use std::time::Instant;

use flate2::read::GzDecoder;
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::math::{self, Car, Ned, Rotation, Sensor, Vector3};
use sensor_fusion::navigation::prediction::ImuInput;
use sensor_fusion::navigation::{
    ConstraintValidity, GnssObservation, ImuInterval, MeasurementCovariance, NavigationFilter,
    NominalState, Observations, Phase, VelocityProjection,
};
use sensor_fusion::{Config, GnssSample, ImuSample, SensorFusion, VelocityMode};
use stack_algebra::{Factor, Vector};

const DATASETS: [&str; 9] = [
    "urban-short-turn-loop-nominal-001",
    "urban-short-turn-loop-nominal-002",
    "urban-long-turn-loop-nominal-001",
    "urban-mixed-turns-nominal-001",
    "parking-lot-figure8-nominal-001",
    "urban-stop-go-large-mount-001",
    "mixed-road-long-drive-large-mount-001",
    "mixed-road-long-drive-large-mount-002",
    "covered-parking-urban-drive-gnss-outage-001",
];

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy)]
struct Imu {
    time: f64,
    input: ImuInput,
}

#[derive(Clone, Copy)]
struct Fix {
    time: f64,
    lla: [f64; 3],
    velocity: [f32; 3],
    position_std: [f32; 3],
    velocity_std: [f32; 3],
}

#[derive(Clone, Copy)]
struct Rpy {
    time: f64,
    degrees: [f64; 3],
}

#[derive(Clone, Copy)]
struct Pose {
    time: f64,
    lla: [f64; 3],
    velocity: [f32; 3],
}

struct Recording {
    imu: Vec<Imu>,
    gnss: Vec<Fix>,
    mount: Vec<Rpy>,
    attitude: Vec<Rpy>,
    position: Vec<Pose>,
}

#[derive(Debug)]
struct Metrics {
    start_s: f64,
    end_s: f64,
    raw_apertures: usize,
    accepted_gnss_blocks: usize,
    accepted_turn_apertures: usize,
    non_tilt_turn_apertures: usize,
    tail_samples: usize,
    initial_tilt_deg: f64,
    final_tilt_deg: f64,
    maximum_tail_tilt_deg: f64,
    maximum_tail_quaternion_deg: f64,
    elapsed_s: f64,
}

/// The explicit CI command executes this release-mode gate on Linux and macOS.
/// Ordinary workspace tests avoid replaying the same 0.79 million raw apertures.
#[test]
#[ignore = "committed recorded-data local convergence; run dedicated release CI command"]
#[allow(clippy::assertions_on_constants)]
fn known_installation_prior_converges_on_recorded_turns() {
    assert!(
        !cfg!(debug_assertions),
        "run this recorded-data gate with --release"
    );
    let mut failures = Vec::new();
    for dataset in DATASETS {
        match run_recording(dataset) {
            Ok(metrics) => {
                println!("{dataset}: {metrics:?}");
                if metrics.tail_samples < 50
                    || metrics.accepted_turn_apertures == 0
                    || metrics.non_tilt_turn_apertures == 0
                    || metrics.maximum_tail_tilt_deg > 3.
                    || metrics.final_tilt_deg >= metrics.initial_tilt_deg
                {
                    failures.push(format!("{dataset}: {metrics:?}"));
                }
            }
            Err(error) => failures.push(format!("{dataset}: {error}")),
        }
    }
    assert!(
        failures.is_empty(),
        "recorded local-prior regressions:\n{}",
        failures.join("\n")
    );
}

#[derive(Clone, Copy, Debug, Default)]
struct ErrorSummary {
    samples: usize,
    squared_sum: f64,
    maximum: f64,
    last: f64,
}

impl ErrorSummary {
    fn add(&mut self, error: f64) {
        assert!(error.is_finite(), "nonfinite recorded navigation error");
        self.samples += 1;
        self.squared_sum += error * error;
        self.maximum = self.maximum.max(error.abs());
        self.last = error;
    }

    fn rms(self) -> f64 {
        (self.squared_sum / self.samples as f64).sqrt()
    }
}

#[derive(Debug, Default)]
struct TrackingSummary {
    horizontal_m: ErrorSummary,
    vertical_m: ErrorSummary,
    velocity_mps: ErrorSummary,
}

impl TrackingSummary {
    fn add(&mut self, position_ned: [f32; 3], velocity: [f32; 3]) {
        self.horizontal_m
            .add(f64::from(position_ned[0].hypot(position_ned[1])));
        self.vertical_m.add(f64::from(position_ned[2]));
        self.velocity_mps.add(norm(velocity));
    }
}

/// Match the demo acquisition ordering, without input decimation, a supplied
/// installation, or a reference-derived heading. Observers only evaluate the
/// completed navigation state and cannot change the filter's inputs or prior.
fn replay_default(recording: &Recording, observe: impl FnMut(&SensorFusion)) -> SensorFusion {
    replay_with_config(recording, Config::default(), observe)
}

fn replay_with_config(
    recording: &Recording,
    config: Config,
    mut observe: impl FnMut(&SensorFusion),
) -> SensorFusion {
    let mut fusion = SensorFusion::with_config(config).unwrap();
    let mut imu_index = 0;
    let mut receiver_index = 0;
    let mut last_epoch = None;
    while imu_index < recording.imu.len() || receiver_index < recording.gnss.len() {
        let imu_next = match (
            recording.imu.get(imu_index),
            recording.gnss.get(receiver_index),
        ) {
            (Some(imu), Some(fix)) => imu.time <= fix.time,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        let (input_epoch, update) = if imu_next {
            let sample = recording.imu[imu_index];
            imu_index += 1;
            (
                sample.time,
                fusion.process_imu(ImuSample {
                    t_s: sample.time,
                    gyro_radps: sample.input.angular_rate,
                    accel_mps2: sample.input.specific_force,
                }),
            )
        } else {
            let fix = recording.gnss[receiver_index];
            receiver_index += 1;
            (
                fix.time,
                fusion.process_gnss(GnssSample {
                    t_s: fix.time,
                    lat_deg: fix.lla[0],
                    lon_deg: fix.lla[1],
                    height_m: fix.lla[2],
                    vel_ned_mps: Vector3::from_array(fix.velocity),
                    velocity_mode: VelocityMode::ThreeDimensional,
                    pos_std_m: Vector::from_array(fix.position_std),
                    vel_std_mps: Vector::from_array(fix.velocity_std),
                    velocity_covariance_ned: None,
                    heading_rad: None,
                }),
            )
        };
        assert!(
            update.error.is_none(),
            "input at {input_epoch}: {:?}",
            update.error
        );
        if let Some(filter) = fusion.navigation()
            && last_epoch != Some(filter.epoch_s())
        {
            last_epoch = Some(filter.epoch_s());
            observe(&fusion);
        }
    }
    assert!(
        fusion.navigation().is_some(),
        "default raw replay never initialized"
    );
    assert!(
        fusion.end_trip().error.is_none(),
        "final buffered apertures failed"
    );
    fusion
}

/// Availability and numerical robustness gate for every supported raw fixture.
/// Accuracy is evaluated separately by the targeted tracking tests; a degraded
/// final status is legitimate when the receiver's observations are inconsistent.
#[test]
#[ignore = "committed all-recording default-startup gate; run dedicated release CI command"]
#[allow(clippy::assertions_on_constants)]
fn default_startup_completes_all_bundled_recordings() {
    assert!(
        !cfg!(debug_assertions),
        "run this recorded-data gate with --release"
    );
    for dataset in DATASETS {
        println!("default raw replay: {dataset}");
        let recording = Recording::load(&dataset_root().join(dataset)).unwrap();
        let mut initialized_s = None;
        let fusion = replay_default(&recording, |fusion| {
            initialized_s.get_or_insert(fusion.navigation().unwrap().epoch_s());
        });
        let final_epoch = fusion.navigation().unwrap().epoch_s();
        assert_eq!(final_epoch, recording.imu.last().unwrap().time);
        assert!(
            fusion.solution().is_some(),
            "{dataset}: invalid final solution"
        );
        println!(
            "{dataset}: initialized={initialized_s:?}, final epoch={final_epoch}, \
            raw IMU={}, GNSS={}, final health={:?}",
            recording.imu.len(),
            recording.gnss.len(),
            fusion.health()
        );
    }
}

/// End-to-end acceptance criteria for the demo's unchanged physical profile.
/// Reference values are used only for evaluation after the raw update. The
/// historical heading column is ordinary course, including zero placeholders
/// at rest, and cannot supply an independent heading observation.
#[test]
#[ignore = "committed default-startup full-navigation regression; run dedicated release CI command"]
fn covered_parking_default_startup_tracks_recorded_navigation() {
    check_covered_parking_tracks_recorded_navigation(Config::default());
}

#[allow(clippy::assertions_on_constants)]
fn check_covered_parking_tracks_recorded_navigation(config: Config) {
    assert!(
        !cfg!(debug_assertions),
        "run this recorded-data gate with --release"
    );
    let pseudo_stride = config.filter.pseudo_measurement_stride.get();
    let recording =
        Recording::load(&dataset_root().join("covered-parking-urban-drive-gnss-outage-001"))
            .unwrap();
    let mut initialized_s = None;
    let mut ready_s = None;
    let mut next_sample_s = 0.;
    let mut initial_accelerometer_correction = 0.;
    let mut startup = TrackingSummary::default();
    let mut preoutage = TrackingSummary::default();
    let mut outage = TrackingSummary::default();
    let mut recovery = TrackingSummary::default();
    let mut moving_attitude_deg = ErrorSummary::default();
    let mut moving_heading_deg = ErrorSummary::default();
    let mut tail_mount_tilt_deg = ErrorSummary::default();
    let mut gnss_blocks = [[0_usize; 2]; 2];
    let mut timing_rejected = 0;
    let mut recovered_fix_s = None;
    let final_epoch = recording.imu.last().unwrap().time;

    replay_with_config(&recording, config, |fusion| {
        let filter = fusion.navigation().unwrap();
        let epoch = filter.epoch_s();
        if initialized_s.is_none() {
            initialized_s = Some(epoch);
            initial_accelerometer_correction = norm(filter.state().b_f.into_array());
        }
        if fusion.mount_ready() && ready_s.is_none() {
            ready_s = Some(epoch);
        }
        if let Some(report) = fusion.diagnostics() {
            if (300. ..1122.5).contains(&epoch) {
                for (index, counts) in gnss_blocks.iter_mut().enumerate() {
                    let block = report.diagnostics.blocks[index];
                    if block.present {
                        counts[usize::from(!block.accepted)] += 1;
                    }
                }
                timing_rejected += usize::from(report.timing_rejected);
            }
            if (1250. ..1280.).contains(&epoch)
                && report.diagnostics.blocks[..2]
                    .iter()
                    .all(|b| b.present && b.accepted)
                && recovered_fix_s.is_none()
            {
                recovered_fix_s = Some(epoch);
            }
        }
        if epoch < next_sample_s {
            return;
        }
        next_sample_s = epoch.floor() + 1.;
        let solution = fusion.solution().expect("finite navigation covariance");
        let state = filter.state();
        let reference = nearest(&recording.position, epoch, |p| p.time).unwrap();
        // The reference export has a 2.54s gap near 481s. Navigation still
        // consumes every raw input; a missing reference cannot define an error.
        if (reference.time - epoch).abs() > 0.05 {
            return;
        }
        let ref_ecef = math::geodetic_to_ecef(
            reference.lla[0].to_radians(),
            reference.lla[1].to_radians(),
            reference.lla[2],
        )
        .unwrap();
        let q_ne = math::ned_to_ecef(reference.lla[0].to_radians(), reference.lla[1].to_radians())
            .unwrap()
            .inverse();
        let position_error = q_ne
            .rotate(Vector3::from_array(core::array::from_fn(|i| {
                (state.x_e[i] - ref_ecef[i]) as f32
            })))
            .into_array();
        let velocity = q_ne.rotate(state.v_e).into_array();
        let velocity_error = core::array::from_fn(|i| velocity[i] - reference.velocity[i]);
        if epoch < 300. {
            startup.add(position_error, velocity_error);
        }
        if (300. ..1122.5).contains(&epoch) {
            preoutage.add(position_error, velocity_error);
        }
        if (1122.5..1250.).contains(&epoch) {
            outage.add(position_error, velocity_error);
        }
        if (1280. ..1310.).contains(&epoch) {
            recovery.add(position_error, velocity_error);
        }

        // Recorded pitch becomes nearly +/-90 degrees at some stationary fixes
        // because the reference uses velocity direction. Evaluate attitude only
        // when receiver speed supplies a meaningful direction of travel.
        let fix = nearest(&recording.gnss, epoch, |g| g.time).unwrap();
        if (300. ..1122.5).contains(&epoch)
            && (fix.time - epoch).abs() < 0.6
            && fix.velocity[0].hypot(fix.velocity[1]) >= 3.
        {
            let attitude = nearest(&recording.attitude, epoch, |a| a.time).unwrap();
            assert!(
                (attitude.time - epoch).abs() <= 0.05,
                "reference attitude gap"
            );
            let actual = q_ne
                .compose(&state.car_attitude())
                .quaternion()
                .into_array();
            let expected = quaternion(attitude.degrees);
            let dot = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| f64::from(*a) * f64::from(b))
                .sum::<f64>();
            moving_attitude_deg.add(2. * dot.abs().clamp(0., 1.).acos().to_degrees());
            let [w, x, y, z] = actual.map(f64::from);
            let yaw = (2. * (w * z + x * y)).atan2(1. - 2. * (y * y + z * z));
            let error = yaw - attitude.degrees[2].to_radians();
            moving_heading_deg.add(error.sin().atan2(error.cos()).to_degrees());
        }
        if epoch >= final_epoch - 60. {
            let reference = nearest(&recording.mount, epoch, |m| m.time).unwrap();
            tail_mount_tilt_deg.add(tilt_degrees(
                state.q_cs,
                legacy_mount(reference.degrees).unwrap(),
            ));
        }
        assert!(
            solution
                .velocity_n
                .as_vector()
                .iter()
                .all(|x| x.is_finite())
        );
    });
    println!(
        "covered parking, pseudo stride {pseudo_stride}: initialized={initialized_s:?}, ready={ready_s:?}, \
        initial accelerometer correction={initial_accelerometer_correction}, \
        receiver blocks [accepted,rejected]={gnss_blocks:?}, timing_rejected={timing_rejected}, \
        recovered fix={recovered_fix_s:?}\nstartup={startup:?}\npreoutage={preoutage:?}\noutage={outage:?}\n\
        recovery={recovery:?}\nmoving attitude={moving_attitude_deg:?}, \
        moving heading={moving_heading_deg:?}, tail mount tilt={tail_mount_tilt_deg:?}"
    );

    // These are application acceptance bounds, not parameters used by the
    // filter. They reject divergence while allowing the recorded receiver's
    // metre-scale errors and differences between reference estimators.
    assert!(
        initialized_s.is_some_and(|t| t < 300.),
        "initialization missed early driving excitation"
    );
    assert!(
        initial_accelerometer_correction < 1.,
        "gravity mismatch became an implausible bias"
    );
    assert!(
        startup.horizontal_m.rms() < 10.,
        "startup horizontal RMS: {startup:?}"
    );
    assert!(
        startup.velocity_mps.rms() < 2.,
        "startup velocity RMS: {startup:?}"
    );
    assert!(
        ready_s.is_some_and(|t| t < 1122.5),
        "mount tilt did not converge before outage"
    );
    assert!(
        preoutage.horizontal_m.samples >= 750,
        "insufficient preoutage navigation coverage"
    );
    assert!(
        preoutage.horizontal_m.rms() < 5.,
        "preoutage horizontal RMS: {preoutage:?}"
    );
    assert!(
        preoutage.vertical_m.rms() < 10.,
        "preoutage vertical RMS: {preoutage:?}"
    );
    assert!(
        preoutage.velocity_mps.rms() < 1.,
        "preoutage velocity RMS: {preoutage:?}"
    );
    assert!(moving_attitude_deg.samples >= 500);
    assert!(
        moving_attitude_deg.rms() < 5.,
        "moving attitude: {moving_attitude_deg:?}"
    );
    assert!(
        moving_heading_deg.rms() < 5.,
        "moving heading: {moving_heading_deg:?}"
    );
    for [accepted, rejected] in gnss_blocks {
        assert!(
            accepted > 1400 && accepted > 9 * rejected,
            "receiver aiding was lost"
        );
    }
    assert!(
        outage.horizontal_m.samples >= 120,
        "outage trajectory missing"
    );
    // The recorded reference estimator defines a regression envelope, not
    // independent field ground truth. Previously validated replay measured
    // 6.36 m horizontal RMS, 19.16 m peak and 9.57 m vertical RMS. Every pseudo
    // cadence uses these same acceptance limits.
    assert!(
        outage.horizontal_m.rms() < 10.,
        "outage horizontal RMS: {outage:?}"
    );
    assert!(
        outage.horizontal_m.maximum < 30.,
        "outage horizontal maximum: {outage:?}"
    );
    assert!(
        outage.vertical_m.rms() < 15.,
        "outage vertical RMS: {outage:?}"
    );
    assert!(
        recovered_fix_s.is_some(),
        "receiver did not recover within 30 seconds"
    );
    assert!(recovery.horizontal_m.samples >= 25);
    assert!(
        recovery.horizontal_m.rms() < 5.,
        "postoutage horizontal RMS: {recovery:?}"
    );
    assert!(
        recovery.velocity_mps.rms() < 1.,
        "postoutage velocity RMS: {recovery:?}"
    );
    assert!(tail_mount_tilt_deg.samples >= 50 && tail_mount_tilt_deg.maximum < 3.);
}

/// This recording creeps for longer than one alignment window after its last
/// quiet gravity observation. Startup must preserve that gravity information
/// while rebasing velocity differences, rather than wait for the next stop.
#[test]
#[ignore = "committed slow-creep startup regression; run dedicated release CI command"]
fn stop_go_default_alignment_survives_slow_creep_before_acceleration() {
    check_stop_go_alignment_and_tracking(Config::default());
}

#[allow(clippy::assertions_on_constants)]
fn check_stop_go_alignment_and_tracking(config: Config) {
    assert!(
        !cfg!(debug_assertions),
        "run this recorded-data gate with --release"
    );
    let pseudo_stride = config.filter.pseudo_measurement_stride.get();
    let recording = Recording::load(&dataset_root().join("urban-stop-go-large-mount-001")).unwrap();
    let mut initialized_s = None;
    let mut ready_s = None;
    let mut initial_accelerometer_correction = 0.;
    let mut next_sample_s = 0.;
    let mut startup = TrackingSummary::default();
    let mut tracking = TrackingSummary::default();
    let mut moving_heading_deg = ErrorSummary::default();
    let mut tail_mount_tilt_deg = ErrorSummary::default();
    let mut gnss_blocks = [[0_usize; 2]; 2];
    let final_epoch = recording.imu.last().unwrap().time;

    let fusion = replay_with_config(&recording, config, |fusion| {
        let filter = fusion.navigation().unwrap();
        let epoch = filter.epoch_s();
        let state = filter.state();
        if initialized_s.is_none() {
            initialized_s = Some(epoch);
            initial_accelerometer_correction = norm(state.b_f.into_array());
        }
        if fusion.mount_ready() && ready_s.is_none() {
            ready_s = Some(epoch);
        }
        if let Some(report) = fusion.diagnostics() {
            for (index, counts) in gnss_blocks.iter_mut().enumerate() {
                let block = report.diagnostics.blocks[index];
                if block.present {
                    counts[usize::from(!block.accepted)] += 1;
                }
            }
        }
        if epoch < next_sample_s {
            return;
        }
        next_sample_s = epoch.floor() + 1.;
        let reference = nearest(&recording.position, epoch, |p| p.time).unwrap();
        if (reference.time - epoch).abs() > 0.05 {
            return;
        }
        let ref_ecef = math::geodetic_to_ecef(
            reference.lla[0].to_radians(),
            reference.lla[1].to_radians(),
            reference.lla[2],
        )
        .unwrap();
        let q_ne = math::ned_to_ecef(reference.lla[0].to_radians(), reference.lla[1].to_radians())
            .unwrap()
            .inverse();
        let position_error = q_ne
            .rotate(Vector3::from_array(core::array::from_fn(|i| {
                (state.x_e[i] - ref_ecef[i]) as f32
            })))
            .into_array();
        let velocity = q_ne.rotate(state.v_e).into_array();
        let velocity_error = core::array::from_fn(|i| velocity[i] - reference.velocity[i]);
        if epoch < 200. {
            startup.add(position_error, velocity_error);
        } else {
            tracking.add(position_error, velocity_error);
        }
        let fix = nearest(&recording.gnss, epoch, |g| g.time).unwrap();
        if epoch >= 200.
            && (fix.time - epoch).abs() < 0.6
            && fix.velocity[0].hypot(fix.velocity[1]) >= 3.
        {
            let attitude = nearest(&recording.attitude, epoch, |a| a.time).unwrap();
            assert!(
                (attitude.time - epoch).abs() <= 0.05,
                "reference attitude gap"
            );
            let [w, x, y, z] = q_ne
                .compose(&state.car_attitude())
                .quaternion()
                .into_array()
                .map(f64::from);
            let yaw = (2. * (w * z + x * y)).atan2(1. - 2. * (y * y + z * z));
            let error = yaw - attitude.degrees[2].to_radians();
            moving_heading_deg.add(error.sin().atan2(error.cos()).to_degrees());
        }
        if epoch >= final_epoch - 60. {
            let reference = nearest(&recording.mount, epoch, |m| m.time).unwrap();
            tail_mount_tilt_deg.add(tilt_degrees(
                state.q_cs,
                legacy_mount(reference.degrees).unwrap(),
            ));
        }
        assert!(
            fusion.solution().is_some(),
            "nonfinite navigation covariance"
        );
    });
    println!(
        "stop-go, pseudo stride {pseudo_stride}: initialized={initialized_s:?}, ready={ready_s:?}, \
        initial accelerometer correction={initial_accelerometer_correction}, \
        receiver blocks [accepted,rejected]={gnss_blocks:?}\nstartup={startup:?}\n\
        tracking={tracking:?}\nmoving heading={moving_heading_deg:?}, \
        tail mount tilt={tail_mount_tilt_deg:?}"
    );
    // Initialization must use the first drive, rather than the next quiet stop
    // near 393 s. Tracking bounds match the metre-scale reference/receiver
    // tolerance of the covered-parking test, with no reference input to startup.
    assert!(
        initialized_s.is_some_and(|t| t < 200.),
        "missed first driving excitation"
    );
    assert!(
        ready_s.is_some_and(|t| t < 250.),
        "mount tilt missed first driving turns"
    );
    assert!(initial_accelerometer_correction < 1.);
    assert!(startup.horizontal_m.samples >= 20);
    assert!(startup.horizontal_m.rms() < 10. && startup.velocity_mps.rms() < 2.);
    assert!(tracking.horizontal_m.samples >= 250);
    assert!(
        tracking.horizontal_m.rms() < 5.,
        "horizontal tracking: {tracking:?}"
    );
    assert!(
        tracking.vertical_m.rms() < 10.,
        "vertical tracking: {tracking:?}"
    );
    assert!(
        tracking.velocity_mps.rms() < 1.,
        "velocity tracking: {tracking:?}"
    );
    assert!(moving_heading_deg.samples >= 150 && moving_heading_deg.rms() < 5.);
    assert!(tail_mount_tilt_deg.samples >= 50 && tail_mount_tilt_deg.maximum < 3.);
    for [accepted, rejected] in gnss_blocks {
        assert!(
            accepted > 500 && accepted > 9 * rejected,
            "receiver aiding was lost"
        );
    }
    assert!(fusion.health().navigation_usable);
}

/// Keep the physical noise profile and reference bounds unchanged when selecting
/// the optional correction on every raw IMU interval instead of the default stride.
#[test]
#[ignore = "committed raw-rate pseudo tracking regression; run dedicated release CI command"]
fn raw_rate_pseudo_updates_retain_recorded_tracking() {
    let mut config = Config::default();
    config.filter.pseudo_measurement_stride = NonZeroU16::MIN;
    check_covered_parking_tracks_recorded_navigation(config);
    check_stop_go_alignment_and_tracking(config);
}

fn norm(vector: [f32; 3]) -> f64 {
    vector
        .iter()
        .map(|x| f64::from(*x).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn run_recording(dataset: &str) -> Result<Metrics> {
    let recording = Recording::load(&dataset_root().join(dataset))?;
    let start = Instant::now();
    let (first_imu, first_gnss) = recording.first_supported_epoch()?;
    let epoch = recording.imu[first_imu].time;
    let pose = nearest(&recording.position, epoch, |x| x.time).ok_or("missing pose")?;
    let attitude = nearest(&recording.attitude, epoch, |x| x.time).ok_or("missing attitude")?;
    let mature = recording.mount.last().ok_or("missing mature mount")?;
    let known_mount = legacy_mount(mature.degrees)?;
    let half_angle = 2.5_f32.to_radians();
    let perturbation = Rotation::<Car, Car>::new([half_angle.cos(), half_angle.sin(), 0., 0.])
        .ok_or("invalid fixed perturbation")?;
    let initial_mount = perturbation.compose(&known_mount);
    let q_en = math::ned_to_ecef(pose.lla[0].to_radians(), pose.lla[1].to_radians())
        .ok_or("invalid reference location")?;
    let q_nc = Rotation::<Ned, Car>::new(quaternion(attitude.degrees))
        .ok_or("invalid reference car attitude")?;
    let initial = NominalState {
        x_e: math::geodetic_to_ecef(
            pose.lla[0].to_radians(),
            pose.lla[1].to_radians(),
            pose.lla[2],
        )
        .ok_or("invalid reference position")?,
        v_e: q_en * Vector3::from_array(pose.velocity),
        q_es: q_en.compose(&q_nc).compose(&known_mount),
        b_f: Vector3::new(0., 0., 0.),
        b_omega: Vector3::new(0., 0., 0.),
        q_cs: initial_mount,
        delay_s: 0.,
        height_m: 0.,
        rear_distance_m: 0.,
    };
    let profile = Config::default();
    let mut config = profile.filter;
    // This experiment studies installation tilt with timestamp/lever priors
    // held fixed. Existing mathematical tests cover their estimation separately.
    config.calibration.time_offset = false;
    config.calibration.antenna_height = false;
    config.calibration.rear_axle_distance = false;
    let mut std = profile.initialization.prior_std;
    std[15] = 10_f32.to_radians();
    std[16] = 10_f32.to_radians();
    let prior = Udu::from_diagonal(std.map(|x| x * x)).map_err(debug)?;
    let mut filter = NavigationFilter::new(config, initial, prior, epoch).map_err(debug)?;
    filter.set_phase(Phase::CoarseAlignment);

    let last_time = recording
        .gnss
        .last()
        .ok_or("missing receiver")?
        .time
        .min(recording.mount.last().ok_or("missing reference")?.time);
    let qualified_turns = recording.qualified_turn_windows();
    let initial_tilt = tilt_degrees(initial_mount, known_mount);
    let mut metrics = Metrics {
        start_s: epoch,
        end_s: epoch,
        raw_apertures: 0,
        accepted_gnss_blocks: 0,
        accepted_turn_apertures: 0,
        non_tilt_turn_apertures: 0,
        tail_samples: 0,
        initial_tilt_deg: initial_tilt,
        final_tilt_deg: initial_tilt,
        maximum_tail_tilt_deg: 0.,
        maximum_tail_quaternion_deg: 0.,
        elapsed_s: 0.,
    };
    let mut receiver_index = first_gnss + 1;
    let mut integrated_duration = 0.;
    let mut phase_turn_checked = false;
    let mut phase_gnss_checked = false;
    for pair in recording.imu[first_imu..].windows(2) {
        let [previous, current] = [pair[0], pair[1]];
        if current.time > last_time {
            break;
        }
        let observation = if receiver_index < recording.gnss.len()
            && recording.gnss[receiver_index].time <= current.time
        {
            let fix = recording.gnss[receiver_index];
            if fix.time <= previous.time {
                return Err(format!(
                    "receiver {} not in ({},{}]",
                    fix.time, previous.time, current.time
                ));
            }
            receiver_index += 1;
            Some(receiver(fix)?)
        } else {
            None
        };
        // Qualification is an offline applicability label from this GNSS
        // window; it does not add a second likelihood or change raw apertures.
        let window = recording.gnss.partition_point(|g| g.time < current.time);
        let turn = window > 0 && window < recording.gnss.len() && qualified_turns[window - 1];
        let interval = ImuInterval {
            start_s: previous.time,
            end_s: current.time,
            input: current.input,
        };
        let observations = Observations {
            gnss: observation,
            constraints: ConstraintValidity {
                rear_axle: false,
                gyro_turn: turn,
            },
        };
        let mut other_phase = ((!phase_turn_checked && turn)
            || (!phase_gnss_checked && observation.is_some()))
        .then(|| {
            let mut other = filter.clone();
            other.set_phase(Phase::Navigation);
            other
        });
        let report = filter.step(interval, observations).map_err(|e| {
            format!(
                "at {}s after {} apertures: {e:?}",
                current.time, metrics.raw_apertures
            )
        })?;
        if let Some(other) = &mut other_phase {
            let comparison = other.step(interval, observations).map_err(debug)?;
            if comparison.correction != report.correction
                || other.state() != filter.state()
                || other.covariance().to_covariance() != filter.covariance().to_covariance()
            {
                return Err(format!(
                    "phase changed joint conditioning at {}",
                    current.time
                ));
            }
            phase_turn_checked |= turn;
            phase_gnss_checked |= observation.is_some();
        }
        for axis in [18, 19, 20] {
            if report.correction[axis] != 0. {
                return Err(format!(
                    "explicitly considered coordinate {axis} changed at {}",
                    current.time
                ));
            }
        }
        metrics.raw_apertures += 1;
        integrated_duration += current.time - previous.time;
        metrics.end_s = current.time;
        metrics.accepted_turn_apertures += usize::from(report.diagnostics.blocks[3].accepted);
        // Includes both direct gyro-correction sensitivity and covariance coupling.
        // The analytic zero-H test separately establishes purely indirect updates.
        metrics.non_tilt_turn_apertures += usize::from(
            observation.is_none()
                && report.diagnostics.blocks[3].accepted
                && report
                    .correction
                    .iter()
                    .enumerate()
                    .any(|(axis, value)| axis != 15 && axis != 16 && *value != 0.),
        );
        metrics.accepted_gnss_blocks += report.diagnostics.blocks[..2]
            .iter()
            .filter(|b| b.accepted)
            .count();
        if observation.is_some() && current.time >= last_time - 30. {
            let reference = nearest(&recording.mount, current.time, |x| x.time)
                .ok_or("missing tail reference")?;
            if (reference.time - current.time).abs() > 0.51 {
                return Err(format!("reference mismatch at {}", current.time));
            }
            let q_ref = legacy_mount(reference.degrees)?;
            let q = filter.state().q_cs;
            let tilt = tilt_degrees(q, q_ref);
            let quaternion = quaternion_degrees(q, q_ref);
            if !tilt.is_finite() || !quaternion.is_finite() {
                return Err("nonfinite tail discrepancy".into());
            }
            metrics.tail_samples += 1;
            metrics.final_tilt_deg = tilt;
            metrics.maximum_tail_tilt_deg = metrics.maximum_tail_tilt_deg.max(tilt);
            metrics.maximum_tail_quaternion_deg =
                metrics.maximum_tail_quaternion_deg.max(quaternion);
        }
    }
    if (integrated_duration - (metrics.end_s - metrics.start_s)).abs() > 1e-8 {
        return Err("raw aperture coverage mismatch".into());
    }
    if !phase_turn_checked || !phase_gnss_checked {
        return Err("phase invariance did not cover both turn and receiver observations".into());
    }
    metrics.elapsed_s = start.elapsed().as_secs_f64();
    Ok(metrics)
}

impl Recording {
    fn load(directory: &Path) -> Result<Self> {
        let imu = csv(directory, "imu")?
            .into_iter()
            .map(|r| Imu {
                time: r[0],
                input: ImuInput {
                    angular_rate: Vector3::new(r[1] as f32, r[2] as f32, r[3] as f32),
                    specific_force: Vector3::new(r[4] as f32, r[5] as f32, r[6] as f32),
                },
            })
            .collect();
        let gnss = csv(directory, "gnss")?
            .into_iter()
            .map(|r| Fix {
                time: r[0],
                lla: [r[1], r[2], r[3]],
                velocity: [r[4] as f32, r[5] as f32, r[6] as f32],
                position_std: [r[7] as f32, r[8] as f32, r[9] as f32],
                velocity_std: [r[10] as f32, r[11] as f32, r[12] as f32],
            })
            .collect();
        let rpy = |kind| -> Result<Vec<Rpy>> {
            Ok(csv(directory, kind)?
                .into_iter()
                .map(|r| Rpy {
                    time: r[0],
                    degrees: [r[1], r[2], r[3]],
                })
                .collect())
        };
        let position = csv(directory, "reference_position")?
            .into_iter()
            .map(|r| Pose {
                time: r[0],
                lla: [r[1], r[2], r[3]],
                velocity: [r[4] as f32, r[5] as f32, r[6] as f32],
            })
            .collect();
        Ok(Self {
            imu,
            gnss,
            mount: rpy("reference_mount")?,
            attitude: rpy("reference_attitude")?,
            position,
        })
    }

    fn first_supported_epoch(&self) -> Result<(usize, usize)> {
        for (gnss_index, fix) in self.gnss.iter().enumerate() {
            let index = self.imu.partition_point(|x| x.time < fix.time);
            if index == 0 || index >= self.imu.len() {
                continue;
            }
            let epoch = self.imu[index].time;
            let Some(mount) = nearest(&self.mount, epoch, |x| x.time) else {
                continue;
            };
            let Some(attitude) = nearest(&self.attitude, epoch, |x| x.time) else {
                continue;
            };
            let Some(position) = nearest(&self.position, epoch, |x| x.time) else {
                continue;
            };
            if mount.degrees != [0.; 3]
                && (mount.time - epoch).abs() <= 0.51
                && (attitude.time - epoch).abs() <= 0.05
                && (position.time - epoch).abs() <= 0.05
            {
                return Ok((index, gnss_index));
            }
        }
        Err("no fully supported reference/receiver/IMU epoch".into())
    }

    fn qualified_turn_windows(&self) -> Vec<bool> {
        self.gnss
            .windows(2)
            .map(|pair| {
                let a = pair[0];
                let b = pair[1];
                let dt = b.time - a.time;
                if dt <= 0. || dt > 1. {
                    return false;
                }
                let speed =
                    0.5 * (a.velocity[0].hypot(a.velocity[1]) + b.velocity[0].hypot(b.velocity[1]));
                let angle = f64::from(
                    b.velocity[1].atan2(b.velocity[0]) - a.velocity[1].atan2(a.velocity[0]),
                );
                let rate = angle.sin().atan2(angle.cos()) / dt;
                if speed <= 3. / 3.6 || rate.abs() <= 2_f64.to_radians() {
                    return false;
                }
                let first = self.imu.partition_point(|x| x.time <= a.time).max(1);
                let last = self
                    .imu
                    .partition_point(|x| x.time < b.time)
                    .min(self.imu.len() - 1);
                let mut integral = [0.; 3];
                let mut duration = 0.;
                for i in first..=last {
                    let overlap = self.imu[i].time.min(b.time) - self.imu[i - 1].time.max(a.time);
                    if overlap > 0. {
                        duration += overlap;
                        for (axis, sum) in integral.iter_mut().enumerate() {
                            *sum += f64::from(self.imu[i].input.angular_rate[axis]) * overlap;
                        }
                    }
                }
                duration > 0.
                    && integral.iter().map(|x| x * x).sum::<f64>().sqrt() / duration
                        > 2_f64.to_radians()
            })
            .collect()
    }
}

fn receiver(fix: Fix) -> Result<GnssObservation> {
    let q_en = math::ned_to_ecef(fix.lla[0].to_radians(), fix.lla[1].to_radians())
        .ok_or("receiver location")?;
    let c = q_en.matrix();
    let mut factor = Factor::<6, 6>::zero();
    for row in 0..3 {
        for col in 0..3 {
            factor[(row, col)] = c[(row, col)] * fix.position_std[col];
            factor[(row + 3, col + 3)] = c[(row, col)] * fix.velocity_std[col];
        }
    }
    Ok(GnssObservation {
        stamp_s: fix.time,
        position_e: math::geodetic_to_ecef(
            fix.lla[0].to_radians(),
            fix.lla[1].to_radians(),
            fix.lla[2],
        )
        .ok_or("receiver position")?,
        velocity_e: q_en * Vector3::from_array(fix.velocity),
        velocity_projection: VelocityProjection::Ecef,
        covariance: MeasurementCovariance::from_factor(factor).map_err(debug)?,
    })
}

fn nearest<T>(samples: &[T], time: f64, epoch: impl Fn(&T) -> f64) -> Option<&T> {
    let i = samples.partition_point(|x| epoch(x) < time);
    match (
        i.checked_sub(1).and_then(|j| samples.get(j)),
        samples.get(i),
    ) {
        (Some(a), Some(b)) => Some(if (epoch(a) - time).abs() <= (epoch(b) - time).abs() {
            a
        } else {
            b
        }),
        (Some(x), None) | (None, Some(x)) => Some(x),
        _ => None,
    }
}

fn legacy_mount(degrees: [f64; 3]) -> Result<Rotation<Car, Sensor>> {
    // Historical reference exports sensor-to-car in FLU. Convert destination
    // axes with R_x(pi); live q_cs always uses car forward/right/down.
    let [w, x, y, z] = quaternion(degrees);
    Rotation::new([x, -w, z, -y]).ok_or_else(|| "invalid reference mount".into())
}

fn quaternion(degrees: [f64; 3]) -> [f32; 4] {
    let (sr, cr) = (0.5 * degrees[0].to_radians()).sin_cos();
    let (sp, cp) = (0.5 * degrees[1].to_radians()).sin_cos();
    let (sy, cy) = (0.5 * degrees[2].to_radians()).sin_cos();
    [
        (cr * cp * cy + sr * sp * sy) as f32,
        (sr * cp * cy - cr * sp * sy) as f32,
        (cr * sp * cy + sr * cp * sy) as f32,
        (cr * cp * sy - sr * sp * cy) as f32,
    ]
}

fn tilt_degrees(a: Rotation<Car, Sensor>, b: Rotation<Car, Sensor>) -> f64 {
    let a = (a.inverse() * Vector3::new(0., 0., 1.)).into_array();
    let b = (b.inverse() * Vector3::new(0., 0., 1.)).into_array();
    let dot = (0..3)
        .map(|i| f64::from(a[i]) * f64::from(b[i]))
        .sum::<f64>();
    let na = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    (dot / (na * nb)).clamp(-1., 1.).acos().to_degrees()
}

fn quaternion_degrees(a: Rotation<Car, Sensor>, b: Rotation<Car, Sensor>) -> f64 {
    let a = a.quaternion().into_array();
    let b = b.quaternion().into_array();
    let dot = (0..4)
        .map(|i| f64::from(a[i]) * f64::from(b[i]))
        .sum::<f64>()
        .abs();
    let na = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    2. * (dot / (na * nb)).clamp(-1., 1.).acos().to_degrees()
}

fn dataset_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find_map(|p| {
            let path = p.join("web/datasets");
            path.is_dir().then_some(path)
        })
        .expect("committed web/datasets directory")
}

fn csv(directory: &Path, name: &str) -> Result<Vec<Vec<f64>>> {
    let path = directory.join(format!("{name}.csv.gz"));
    let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut text = String::new();
    GzDecoder::new(file)
        .read_to_string(&mut text)
        .map_err(debug)?;
    text.lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            line.split(',')
                .map(|v| v.parse::<f64>().map_err(debug))
                .collect()
        })
        .collect()
}

fn debug(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}
