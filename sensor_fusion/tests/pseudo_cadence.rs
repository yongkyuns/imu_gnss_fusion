//! Sparse representative pseudo observations with one shared correction.
use core::num::NonZeroU16;
use sensor_fusion::Config;
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::geodetic::{EARTH_RATE, Vector3};
use sensor_fusion::navigation::prediction::{self, ImuInput};
use sensor_fusion::navigation::{
    ConstraintValidity, FilterConfig, FilterError, GnssObservation, ImuInterval,
    MeasurementCovariance, NavigationFilter, NominalState, Observations, SpectralDensity,
    VelocityProjection,
};
use stack_algebra::Vector;

const TURN: ConstraintValidity = ConstraintValidity {
    rear_axle: false,
    gyro_turn: true,
};
const BOTH: ConstraintValidity = ConstraintValidity {
    rear_axle: true,
    gyro_turn: true,
};

fn configuration(stride: u16) -> FilterConfig {
    let mut config = Config::default().filter;
    config.pseudo_measurement_stride = NonZeroU16::new(stride).unwrap();
    config.noise.imu = SpectralDensity::diagonal(Vector::from_array([0.; 6])).unwrap();
    config.noise.bias_clock = SpectralDensity::diagonal(Vector::from_array([0.; 7])).unwrap();
    config.noise.rear_axle = SpectralDensity::diagonal(Vector::from_array([0.04; 2])).unwrap();
    config.noise.gyro_turn = SpectralDensity::diagonal(Vector::from_array([4e-6; 2])).unwrap();
    config
}

fn stationary() -> (NominalState, ImuInput) {
    let mut values = [0.; 23];
    values[0] = 6_378_137.;
    values[6] = 1.;
    values[16] = 1.;
    let state = NominalState::from_array(values).unwrap();
    let raw = ImuInput {
        specific_force: Vector3::from_vector((-prediction::gravity(state.x_e).0).into_vector()),
        angular_rate: Vector3::from_vector(EARTH_RATE.into_vector()),
    };
    (state, raw)
}

fn turn_filter(stride: u16) -> (NavigationFilter, ImuInput) {
    let (state, mut raw) = stationary();
    raw.angular_rate[2] += 0.4;
    let mut variances = [0.; 21];
    variances[15..17].fill(0.04);
    let prior = Udu::from_diagonal(Vector::from_array(variances)).unwrap();
    (
        NavigationFilter::new(configuration(stride), state, prior, 0.).unwrap(),
        raw,
    )
}

fn interval(filter: &NavigationFilter, input: ImuInput) -> ImuInterval {
    ImuInterval {
        start_s: filter.epoch_s(),
        end_s: filter.epoch_s() + 0.01,
        input,
    }
}

fn constraints(valid: ConstraintValidity) -> Observations {
    Observations {
        gnss: None,
        constraints: valid,
    }
}

fn assert_same_outcome(actual: &NavigationFilter, expected: &NavigationFilter) {
    assert_eq!(actual.state(), expected.state());
    assert_eq!(actual.epoch_s(), expected.epoch_s());
    assert_eq!(
        actual.covariance().to_covariance(),
        expected.covariance().to_covariance()
    );
}

#[test]
fn independent_turn_information_is_preserved_at_equal_eligible_duration() {
    let expected = 1. / (1. / 0.04 + 0.4_f64.powi(2) * 2. / 4e-6);
    for stride in [1, 2, 10, 20] {
        let (mut filter, raw) = turn_filter(stride);
        for sample in 0..200 {
            let report = filter
                .step(interval(&filter, raw), constraints(TURN))
                .unwrap();
            let due = (sample + 1) % usize::from(stride) == 0;
            assert_eq!(report.diagnostics.blocks[3].present, due);
            assert_eq!(report.diagnostics.blocks[3].accepted, due);
            assert_eq!(report.diagnostics.accepted_rows, if due { 2 } else { 0 });
        }
        for variance in &filter.covariance().variances().as_slice()[15..17] {
            assert!(
                (f64::from(*variance) - expected).abs() <= expected * 3e-4,
                "stride={stride}: variance={variance}, expected={expected}"
            );
        }
    }
}

#[test]
fn default_cadence_uses_one_joint_correction_and_does_not_delay_gnss() {
    let (state, raw) = stationary();
    let mut config = Config::default().filter;
    assert_eq!(config.pseudo_measurement_stride.get(), 10);
    config.calibration.time_offset = false;
    let prior = Udu::from_diagonal(Vector::from_array([0.001; 21])).unwrap();
    let mut filter = NavigationFilter::new(config, state, prior, 0.).unwrap();

    // Independent reference: an every-sample filter supplied only the
    // selected constraints, with their independent intensities divided by 10.
    // Shared IMU and bias/clock noise and receiver covariance are unchanged.
    config.pseudo_measurement_stride = NonZeroU16::new(1).unwrap();
    config.noise.rear_axle =
        SpectralDensity::correlated(config.noise.rear_axle.intensity() * 0.1).unwrap();
    let mut reference = NavigationFilter::new(config, state, prior, 0.).unwrap();
    let receiver =
        MeasurementCovariance::diagonal(Vector::from_array([1., 1., 1., 0.04, 0.04, 0.04]))
            .unwrap();

    for sample in 1..=30 {
        let event = interval(&filter, raw);
        // A fix halfway between pseudo epochs, and a coincident fix at 20.
        let gnss = (sample == 5 || sample == 20).then_some(GnssObservation {
            stamp_s: event.start_s + 0.005,
            position_e: state.x_e,
            velocity_e: Vector3::from_array([0.; 3]),
            velocity_projection: VelocityProjection::Ecef,
            covariance: receiver,
        });
        let valid = ConstraintValidity {
            rear_axle: true,
            gyro_turn: false,
        };
        let due = sample % 10 == 0;
        let actual = filter
            .step(
                event,
                Observations {
                    gnss,
                    constraints: valid,
                },
            )
            .unwrap();
        let expected = reference
            .step(
                event,
                Observations {
                    gnss,
                    constraints: if due {
                        valid
                    } else {
                        ConstraintValidity::default()
                    },
                },
            )
            .unwrap();

        assert!(!actual.timing_rejected);
        assert_eq!(actual.diagnostics.blocks[0].present, gnss.is_some());
        assert_eq!(actual.diagnostics.blocks[1].present, gnss.is_some());
        assert_eq!(actual.diagnostics.blocks[2].present, due);
        assert!(!actual.diagnostics.blocks[3].present);
        assert_eq!(
            actual.diagnostics.accepted_rows,
            (if gnss.is_some() { 6 } else { 0 }) + (if due { 2 } else { 0 })
        );
        assert_eq!(
            actual.diagnostics.accepted_rows,
            expected.diagnostics.accepted_rows
        );
        for (a, b) in actual.correction.iter().zip(expected.correction.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        let a = filter.covariance().to_covariance();
        let b = reference.covariance().to_covariance();
        for i in 0..21 {
            for j in 0..21 {
                let scale = (b[(i, i)] * b[(j, j)]).sqrt();
                assert!((a[(i, j)] - b[(i, j)]).abs() <= 2e-4 * scale + 1e-8);
            }
        }
    }
}

#[test]
fn invalid_family_resets_only_its_own_eligible_duration() {
    for invalid_rear in [true, false] {
        let (mut filter, raw) = turn_filter(3);
        let mut reference = filter.clone();
        let interrupted = ConstraintValidity {
            rear_axle: !invalid_rear,
            gyro_turn: invalid_rear,
        };
        for sample in 0..3 {
            let valid = if sample == 1 { interrupted } else { BOTH };
            let reference_valid = if sample < 2 { interrupted } else { BOTH };
            let actual = filter
                .step(interval(&filter, raw), constraints(valid))
                .unwrap();
            let expected = reference
                .step(interval(&reference, raw), constraints(reference_valid))
                .unwrap();
            assert_eq!(
                actual.diagnostics.accepted_rows,
                expected.diagnostics.accepted_rows
            );
            assert_same_outcome(&filter, &reference);
        }
    }
}

#[test]
fn failed_step_does_not_advance_the_cadence() {
    let (mut filter, raw) = turn_filter(3);
    filter
        .step(interval(&filter, raw), constraints(TURN))
        .unwrap();
    let mut reference = filter.clone();
    let mut invalid = interval(&filter, raw);
    invalid.start_s += 0.001;
    assert_eq!(
        filter.step(invalid, constraints(TURN)).unwrap_err(),
        FilterError::NonContiguousInterval
    );
    for due in [false, true] {
        let actual = filter
            .step(interval(&filter, raw), constraints(TURN))
            .unwrap();
        let expected = reference
            .step(interval(&reference, raw), constraints(TURN))
            .unwrap();
        assert_eq!(actual.diagnostics.blocks[3].present, due);
        assert_eq!(actual.correction, expected.correction);
        assert_same_outcome(&filter, &reference);
    }
}
